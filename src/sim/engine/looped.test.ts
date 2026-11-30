import { describe, expect, it } from 'vitest';
import { SYNTH_CLUSTER, SYNTH_GPU } from '../__fixtures__/synthetic';
import { singleDevice } from '../hw/presets';
import { RTX_5090 } from '../hw/presets/nvidia';
import type { ModelSpec, QuantConfig } from '../ir/model';
import { activeParamsFirstPass, activeParamsPerToken, countParams } from '../ir/params';
import { lmHeadResidentWeightBytes } from '../lower/head';
import { blockResidentWeightBytes, type LoweringContext } from '../lower/lower';
import { TINY_LOOP, TINY_LOOPED, tinyLooped } from '../models/referenceLooped';
import { stageSequenceStateBytesPerSeq, stageTierBreakdown, stageWeightBytes } from './memory';
import { simulate } from './simulate';
import type { SimInput } from './types';
import { sharedWeightStageWarnings, validateInput } from './validate';

const BF16: QuantConfig = {
  weights: { dtype: 'bf16' },
  activations: 'bf16',
  kvCache: { dtype: 'bf16' },
};
const PLAIN = tinyLooped();

function ctx(pp = 1, offload?: LoweringContext['offload']): LoweringContext {
  return {
    phase: 'decode',
    seqs: 1,
    qLen: 1,
    kvLen: 2,
    quant: BF16,
    parallel: { tp: 1, pp, dp: 1, ep: 1 },
    ...(offload !== undefined ? { offload } : {}),
  };
}

/** Resident weight bytes of weight layer `id` of the non-looped build. */
function layerBytes(id: number, c = ctx()): number {
  return PLAIN.layers[id].blocks.reduce((sum, b) => sum + blockResidentWeightBytes(b, c, id), 0);
}

describe('memory fit of shared loop weights', () => {
  it('pp 1: resident weights are stored once (equal to the non-looped build)', () => {
    expect(stageWeightBytes(TINY_LOOPED, ctx(), 0)).toBe(stageWeightBytes(PLAIN, ctx(), 0));
  });

  it('pp 2 with the split inside the core: each stage stores its own copy of the groups it runs, once', () => {
    // 9 applications -> stages [0, 4) and [4, 9). Stage 0 runs ids 0, 1, 2, 1; stage 1 runs ids 2, 1, 2, 3, 4.
    const c = ctx(2);
    const sum = (ids: number[]): number => ids.reduce((s, id) => s + layerBytes(id, c), 0);
    const embed = stageWeightBytes(TINY_LOOPED, c, 0) - sum([0, 1, 2]);
    expect(embed).toBe(1000 * 128 * 2); // the embedding shard, bf16
    expect(stageWeightBytes(TINY_LOOPED, c, 1)).toBe(
      sum([1, 2, 3, 4]) + lmHeadResidentWeightBytes(TINY_LOOPED, c),
    );
    // Owners 1 and 2 are consecutive and both used on stages 0 and 1: one note for the range.
    expect(sharedWeightStageWarnings(TINY_LOOPED, 2)).toEqual([
      "layers 1–2's shared (looped) weights are used on pipeline stages 0, 1; each stage holds its own copy",
    ]);
    // pp 3: stages [0, 3), [3, 6), [6, 9). Owner 1 (indices 1, 3, 5) is on stages 0, 1; owner 2 (2, 4, 6) on 0, 1, 2.
    expect(sharedWeightStageWarnings(TINY_LOOPED, 3)).toEqual([
      "layer 1's shared (looped) weights are used on pipeline stages 0, 1; each stage holds its own copy",
      "layer 2's shared (looped) weights are used on pipeline stages 0, 1, 2; each stage holds its own copy",
    ]);
    expect(sharedWeightStageWarnings(TINY_LOOPED, 1)).toEqual([]);
    expect(sharedWeightStageWarnings(PLAIN, 2)).toEqual([]);
  });

  it('KV state is per application: global applications grow with context, local ones stop at the window', () => {
    const growth = (model: ModelSpec): number =>
      (stageSequenceStateBytesPerSeq(model, ctx(), 0, 2000) -
        stageSequenceStateBytesPerSeq(model, ctx(), 0, 1000)) /
      1000;
    // Global applications: id 2 × 3 passes + id 4 = 4, each 2 (K, V) · 2 kv heads · 32 · 2 B = 256 B/token.
    expect(growth(TINY_LOOPED)).toBe(4 * 256);
    // Non-looped: ids 2 and 4 only.
    expect(growth(PLAIN)).toBe(2 * 256);
    // Local applications (ids 0, 1 × 3, 3: 5 of them) hold 16 tokens each beyond the window.
    const local = 16 * 256;
    expect(stageSequenceStateBytesPerSeq(TINY_LOOPED, ctx(), 0, 1000)).toBe(
      4 * 1000 * 256 + 5 * local,
    );
  });

  it('offloaded experts: the host tier holds each shared MoE group once', () => {
    const offload: LoweringContext['offload'] = {
      prefetchAccuracy: 0,
      routedExperts: [
        {
          tier: 'host_ram',
          layers: { from: 0, to: TINY_LOOPED.layers.length },
          residentFraction: 0.5,
          hitRatio: 0.5,
          includeDraft: false,
        },
      ],
    };
    const plainOffload = {
      ...offload,
      routedExperts: [{ ...offload.routedExperts![0], layers: { from: 0, to: 5 } }],
    };
    const looped = stageTierBreakdown(TINY_LOOPED, ctx(1, offload), 0).host_ram.routedExperts;
    // 4 MoE weight groups × 8 experts × 3·128·64·2 B
    expect(looped).toBe(4 * 8 * 3 * 128 * 64 * 2);
    expect(looped).toBe(stageTierBreakdown(PLAIN, ctx(1, plainOffload), 0).host_ram.routedExperts);
    expect(stageWeightBytes(TINY_LOOPED, ctx(1, offload), 0)).toBe(
      stageWeightBytes(PLAIN, ctx(1, plainOffload), 0),
    );
  });
});

describe('group weights only the repeats run (a loop-gate stand-in)', () => {
  // A 4-tap short conv over h = 128 (512 params, 1024 B in bf16) on every repeat of the core, none on pass 0: like
  // Inkling-2's loop gate, shared by the passes of a core layer but executed from pass 2 on.
  const gate = { kind: 'short_conv' as const, name: 'loop_gate', dim: 128, kernel: 4 };
  const model: ModelSpec = {
    ...TINY_LOOPED,
    layers: TINY_LOOPED.layers.map((l) =>
      l.weightsFromLayer === undefined ? l : { ...l, blocks: [gate, ...l.blocks] },
    ),
  };
  const gateBytes = blockResidentWeightBytes(gate, ctx());

  it('is counted once per weight group in params and resident bytes', () => {
    expect(gateBytes).toBe(512 * 2);
    expect(countParams(model)).toBe(countParams(TINY_LOOPED) + 2 * 512);
    expect(activeParamsFirstPass(model)).toBe(activeParamsFirstPass(TINY_LOOPED));
    // Executed 4 times (2 core layers × passes 2 and 3).
    expect(activeParamsPerToken(model)).toBe(activeParamsPerToken(TINY_LOOPED) + 4 * 512);
    expect(stageWeightBytes(model, ctx(), 0)).toBe(
      stageWeightBytes(TINY_LOOPED, ctx(), 0) + 2 * gateBytes,
    );
  });

  it('pp 2: a stage stores the gate of a group only if one of its members there runs it', () => {
    // Stage 0 [0, 4): group 1 = {1, 3} (3 runs the gate), group 2 = {2} (owner only). Stage 1 [4, 9): groups 2 = {4, 6}
    // and 1 = {5}, all repeats.
    expect(stageWeightBytes(model, ctx(2), 0)).toBe(
      stageWeightBytes(TINY_LOOPED, ctx(2), 0) + gateBytes,
    );
    expect(stageWeightBytes(model, ctx(2), 1)).toBe(
      stageWeightBytes(TINY_LOOPED, ctx(2), 1) + 2 * gateBytes,
    );
  });
});
describe('simulating a looped model', () => {
  const input = (over: Partial<SimInput> = {}): SimInput => ({
    model: TINY_LOOPED,
    quant: BF16,
    parallel: { tp: 1, pp: 1, dp: 1, ep: 1 },
    workload: { batch: 1, promptLen: 256, decodeContextLen: 1024 },
    hardware: { device: RTX_5090, topology: singleDevice(RTX_5090) },
    ...over,
  });

  it('validates, and decode is slower than one pass while resident weights are the same', () => {
    expect(validateInput(input())).toEqual([]);
    const looped = simulate(input());
    const onePass = simulate(input({ model: tinyLooped({ ...TINY_LOOP, numPasses: 1 }) }));
    expect(looped.decode.tokensPerSec).toBeGreaterThan(0);
    expect(looped.decode.tokensPerSec).toBeLessThan(onePass.decode.tokensPerSec);
    expect(looped.memory.perStage[0].weightBytes).toBe(onePass.memory.perStage[0].weightBytes);
    expect(looped.decode.stages[0].layers.filter((l) => l.name.startsWith('layer.'))).toHaveLength(
      9,
    );
  });

  it('pp 2 warns that a shared group is stored on two stages', () => {
    const r = simulate(
      input({
        parallel: { tp: 1, pp: 2, dp: 1, ep: 1 },
        hardware: { device: SYNTH_GPU, topology: SYNTH_CLUSTER },
      }),
    );
    expect(r.warnings.filter((w) => w.includes('shared (looped) weights'))).toHaveLength(1);
  });

  it('an expert offload rule that splits a shared weight group is rejected; one covering the group is fine', () => {
    const withRule = (layers?: { from: number; to: number }): SimInput =>
      input({
        deployment: {
          offload: {
            routedExperts: {
              tier: 'host_ram',
              residentFraction: 0.5,
              hitRatio: { kind: 'uniform' },
              ...(layers !== undefined ? { layers } : {}),
            },
          },
        },
      });
    // [0, 4) holds ids 0, 1, 2 and pass 1 of id 1, but not pass 1 of id 2 (index 4) nor pass 2 (indices 5, 6).
    expect(validateInput(withRule({ from: 0, to: 4 }))).toEqual([
      'deployment.offload.routedExperts: layers 2 and 4 share weights (looped layers) but fall under different placement rules; place every application of a shared layer alike',
      'deployment.offload.routedExperts: layers 1 and 5 share weights (looped layers) but fall under different placement rules; place every application of a shared layer alike',
    ]);
    expect(validateInput(withRule({ from: 7, to: 9 }))).toEqual([]);
    expect(validateInput(withRule({ from: 1, to: 7 }))).toEqual([]);
    expect(validateInput(withRule())).toEqual([]);
  });
});

// Inkling-2 family (`inkling2`, `inkling2_loop`) from the repos' config.json, /api/models and hf_quant_config.json at
// HF main (fixtures, see src/sim/models/__fixtures__/README.md). Parameter targets: the safetensors headers
// (thinkingmachines/Inkling-2-Mini model-00001-of-00001.safetensors, Inkling-2-small's 24 shards: text model
// 26,070.4 M / 593,723.0 M, vision tower 318,256,128 / 327,693,312, sum = the Hub's safetensors.total) and the model
// cards (Mini "26.4B, 3.4B active … 5.4B with 3 passes", Small "594B total, 17B active").

import { describe, expect, it } from 'vitest';
import { B200 } from '../../../hw/presets/nvidia-datacenter';
import { HGX_B200_8 } from '../../../hw/presets/topologies';
import { singleDevice } from '../../../hw/presets';
import type { HardwareStack } from '../../../hw/types';
import { distinctWeightLayers, weightLayerIds } from '../../../ir/loop';
import { opBytes } from '../../../ir/metrics';
import type { BlockSpec, GqaAttentionBlock, ModelSpec, QuantConfig } from '../../../ir/model';
import { activeParamsFirstPass, activeParamsPerToken, countParams } from '../../../ir/params';
import { stageWeightBytes } from '../../../engine/memory';
import { simulate } from '../../../engine/simulate';
import { blockSequenceStateBytes, lowerModel, type LoweringContext } from '../../../lower/lower';
import { fixtureRepoFiles } from '../../__fixtures__/fixtures.testutil';
import { dispatchFamily } from '../dispatch';
import { mapHfModel } from '../index';
import { isJsonObject } from '../reader';
import { unwrapTextConfig } from '../textConfig';
import type { HfMapResult, HfRepoFiles } from '../types';

const MINI = 'thinkingmachines/Inkling-2-Mini';
const SMALL = 'thinkingmachines/Inkling-2-small';

function mapOk(files: HfRepoFiles): Extract<HfMapResult, { kind: 'ok' }> {
  const r = mapHfModel(files);
  if (r.kind !== 'ok') throw new Error(`${files.id}: ${JSON.stringify(r)}`);
  return r;
}
const mini = () => mapOk(fixtureRepoFiles(MINI));
const small = () => mapOk(fixtureRepoFiles(SMALL));

/** Mini's files with `text_config.loop_config` patched (or removed with `undefined`). */
function miniWithLoop(loop: Record<string, unknown> | undefined): HfRepoFiles {
  const files = fixtureRepoFiles(MINI);
  if (!isJsonObject(files.config) || !isJsonObject(files.config.text_config))
    throw new Error('fixture shape');
  const { loop_config: _old, ...text } = files.config.text_config;
  void _old;
  const config = {
    ...files.config,
    text_config: loop === undefined ? text : { ...text, loop_config: loop },
  };
  return { ...files, config };
}
const MINI_LOOP = { core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false };

const attnOf = (blocks: BlockSpec[]): GqaAttentionBlock => {
  const a = blocks.find((b) => b.kind === 'gqa_attention');
  if (a?.kind !== 'gqa_attention') throw new Error('no attention');
  return a;
};
const isGlobal = (blocks: BlockSpec[]) => attnOf(blocks).slidingWindow === undefined;

function decodeCtx(quant: QuantConfig, kvLen = 8192): LoweringContext {
  return {
    phase: 'decode',
    seqs: 1,
    qLen: 1,
    kvLen,
    quant,
    parallel: { tp: 1, pp: 1, dp: 1, ep: 1 },
  };
}

/** Σ per-sequence state of the blocks `pick` selects, at `tokens` of context. Unit: bytes. */
function stateBytes(
  m: ModelSpec,
  q: QuantConfig,
  tokens: number,
  pick: (b: BlockSpec) => boolean = () => true,
): number {
  const c = decodeCtx(q, tokens);
  return m.layers
    .flatMap((l) => l.blocks)
    .filter(pick)
    .reduce((s, b) => s + blockSequenceStateBytes(b, c, tokens), 0);
}

/** Weight bytes the ops of each layer application read in one decode step of one sequence (tp 1). Unit: bytes. */
function weightBytesRead(m: ModelSpec, q: QuantConfig): Map<number, number> {
  const out = new Map<number, number>();
  for (const l of lowerModel(m, decodeCtx(q)).stages[0].layers) {
    if (l.layerIndex === null) continue;
    out.set(
      l.layerIndex,
      l.ops.reduce((s, op) => s + opBytes(op).weightBytes, 0),
    );
  }
  return out;
}

describe('Inkling-2: dispatch and config parsing', () => {
  it('both repos dispatch to inkling2 by their architecture; text_config has its own model_type only in Mini', () => {
    for (const [id, arch, textType] of [
      [MINI, 'Inkling2LoopForConditionalGeneration', 'inkling2_loop_text'],
      [SMALL, 'Inkling2ForConditionalGeneration', null],
    ] as const) {
      const u = unwrapTextConfig(fixtureRepoFiles(id).config);
      if (u.kind !== 'ok') throw new Error('unwrap');
      expect(u.view.textModelType).toBe(textType);
      const hit = dispatchFamily(u.view);
      expect(hit).toMatchObject({ key: 'architecture', value: arch });
      expect(hit?.entry.family).toBe('inkling2');
    }
  });

  it('Mini: 48 layer applications over 24 weight layers (6 + 3·12 + 6); Small: 48 without a loop', () => {
    const m = mini().model;
    expect(m.layers).toHaveLength(48);
    expect(distinctWeightLayers(m)).toBe(24);
    expect(m.layers[18]).toMatchObject({ name: 'layer.6.pass1', weightsFromLayer: 6 });
    expect(m.layers[30]).toMatchObject({ name: 'layer.6.pass2', weightsFromLayer: 6 });
    expect(m.layers[42].name).toBe('layer.18');
    expect(m.tieEmbeddings).toBe(false);
    const s = small().model;
    expect(s.layers).toHaveLength(48);
    expect(distinctWeightLayers(s)).toBe(48);
    expect(s.layers.some((l) => l.weightsFromLayer !== undefined)).toBe(false);
  });

  it('attention: local/global from local_layer_ids per application; gate, relative bias, K/V convs, no RoPE', () => {
    const m = mini().model;
    const ids = weightLayerIds(m);
    const globals = m.layers.flatMap((l, i) => (isGlobal(l.blocks) ? [ids[i]] : []));
    // Global weight layers 5, 11, 17, 23; 11 and 17 are in the core and run 3 times.
    expect(globals).toEqual([5, 11, 17, 11, 17, 11, 17, 23]); // execution order: prelude, 3 passes, tail
    const small8 = small().model.layers.filter((l) => isGlobal(l.blocks)).length;
    expect(small8).toBe(8);
    const local = attnOf(m.layers[0].blocks);
    expect(local).toMatchObject({
      heads: 24,
      kvHeads: 8,
      headDim: 128,
      slidingWindow: 1024,
      rope: false,
      qkNorm: true,
      outputGate: true,
      relativeBias: { relDim: 16, extentTokens: 1024 },
      kvConvKernel: 4,
    });
    expect(attnOf(m.layers[5].blocks).relativeBias).toEqual({ relDim: 16, extentTokens: 1024 });
    const moe = m.layers[0].blocks.find((b) => b.kind === 'moe');
    expect(moe).toMatchObject({
      experts: 128,
      topK: 8,
      expertIntermediate: 1152,
      sharedExperts: 0,
      activation: 'situ',
    });
    // Attention residual candidates follow the layer id: pass 2 of id 7 mixes what pass 0 mixes.
    const mixes = (i: number) =>
      m.layers[i].blocks.flatMap((b) => (b.kind === 'residual_mix' ? [b.candidates] : []));
    expect(mixes(31)).toEqual(mixes(7));
    expect(mixes(7)).toEqual([3, 3]); // ceil(7/6) + 1 before attention, floor(7/6) + 2 before the MLP
  });

  it('loop gates only in the repeats (passes ≥ 2): 3 + 1 gates of rank 64 over 2 message candidates', () => {
    const m = mini().model;
    const gated = m.layers.flatMap((l, i) =>
      l.blocks.some((b) => b.kind === 'loop_gate') ? [i] : [],
    );
    expect(gated).toEqual(Array.from({ length: 24 }, (_, k) => 18 + k));
    expect(m.layers[18].blocks.filter((b) => b.kind === 'loop_gate')).toEqual([
      {
        kind: 'loop_gate',
        name: 'mixer_loop_gate',
        dim: 2304,
        rank: 64,
        gates: 3,
        messageCandidates: 2,
      },
      {
        kind: 'loop_gate',
        name: 'ffn_loop_gate',
        dim: 2304,
        rank: 64,
        gates: 1,
        messageCandidates: 2,
      },
    ]);
  });

  it('a bad loop_config is an invalid_config; no loop_config is the plain 24-layer stack', () => {
    const bad = mapHfModel(miniWithLoop({ ...MINI_LOOP, core_end: 30 }));
    expect(bad.kind).toBe('invalid_config');
    const plain = mapOk(miniWithLoop(undefined)).model;
    expect(plain.layers).toHaveLength(24);
    expect(plain.layers.some((l) => l.blocks.some((b) => b.kind === 'loop_gate'))).toBe(false);
  });
});

describe('Inkling-2: parameters (addendum-2 targets)', () => {
  it('Mini: text model 26.07 B (±0.5%), + vision = Hub total 26.39 B, param check ok; MTP excluded', () => {
    const r = mini();
    expect(Math.abs(countParams(r.model) / 26.0704e9 - 1)).toBeLessThan(0.005);
    expect(r.excluded).toEqual({
      mtpParamsEstimate: 0,
      visionParamsEstimate: 318_256_128,
      parts: ['MTP', 'vision tower'],
    });
    expect(r.paramCheck.status).toBe('ok');
    expect(Math.abs((countParams(r.model) + 318_256_128) / 26.4e9 - 1)).toBeLessThan(0.01);
  });

  it('Mini active: effective (3 passes) ≈ 5.4 B (±2%); first pass ≈ 3.11 B, not the card’s 3.4 B', () => {
    const m = mini().model;
    expect(Math.abs(activeParamsPerToken(m) / 5.4e9 - 1)).toBeLessThan(0.02);
    // One pass, embedding + unembedding included: 3.108 B. The card's 3.4 B is not one consistent convention with
    // its 5.4 B (+ vision it is 3.43 B; the researcher's 3.14 B also counts the 28.3 M loop-gate weights, which the
    // first pass does not run). See docs/hf-loader.md §6.
    expect(Math.abs(activeParamsFirstPass(m) / 3.108e9 - 1)).toBeLessThan(0.01);
    // Each extra pass adds the core's 12 layers again plus their loop gates: ≈ 1.12 B (card: "about 1.0B").
    const perPass = (activeParamsPerToken(m) - activeParamsFirstPass(m)) / 2;
    expect(perPass / 1e9).toBeCloseTo(1.12, 1);
  });

  it('Small: text 593.72 B (±0.5%), + vision ≈ 594 B; active without embedding/unembedding ≈ 17 B (±2%)', () => {
    const r = small();
    const m = r.model;
    expect(Math.abs(countParams(m) / 593.723e9 - 1)).toBeLessThan(0.005);
    expect(
      Math.abs((countParams(m) + r.excluded.visionParamsEstimate) / 594.05e9 - 1),
    ).toBeLessThan(0.005);
    expect(r.excluded.visionParamsEstimate).toBe(327_693_312);
    const outer = 2 * m.vocab * m.hidden + m.hidden;
    expect(Math.abs((activeParamsPerToken(m) - outer) / 17e9 - 1)).toBeLessThan(0.02);
    expect(activeParamsFirstPass(m)).toBe(activeParamsPerToken(m));
  });

  it('one pass instead of three: the same weights except the loop gates (12 core layers × 2,368,512)', () => {
    const three = mini().model;
    const one = mapOk(miniWithLoop({ ...MINI_LOOP, num_passes: 1 })).model;
    expect(one.layers).toHaveLength(24);
    expect(countParams(three) - countParams(one)).toBe(12 * 2_368_512);
  });
});

describe('Inkling-2: KV cache and state', () => {
  it.each([MINI, SMALL])(
    '%s: growth per token between long contexts = 8 global applications × 2·8·128 × 2 B = 32,768 B',
    (id) => {
      const r = mapOk(fixtureRepoFiles(id));
      const q = r.quant.quant;
      const a = 1 << 16;
      const b = a + (1 << 12);
      expect((stateBytes(r.model, q, b) - stateBytes(r.model, q, a)) / (b - a)).toBe(32_768);
    },
  );

  it('local (sliding-window) applications stay constant beyond the 1024-token window', () => {
    const r = mini();
    const swa = (b: BlockSpec) => b.kind === 'gqa_attention' && b.slidingWindow !== undefined;
    const q = r.quant.quant;
    expect(stateBytes(r.model, q, 1 << 20, swa)).toBe(stateBytes(r.model, q, 1024, swa));
    expect(stateBytes(r.model, q, 1023, swa)).toBeLessThan(stateBytes(r.model, q, 1024, swa));
    // 1M context, global KV: 8 × 4096 B × 2^20 = 34.4 GB per sequence (bf16).
    const global = (b: BlockSpec) => b.kind === 'gqa_attention' && b.slidingWindow === undefined;
    const kv1M = stateBytes(r.model, q, 1 << 20, global);
    expect(kv1M - stateBytes(r.model, q, 0, global)).toBe(8 * 4096 * (1 << 20));
  });
});

describe('Inkling-2-Mini: loop lowering', () => {
  it('each pass runs the full core: op lists per application equal across passes (plus the gates)', () => {
    const r = mini();
    const layers = lowerModel(r.model, decodeCtx(r.quant.quant)).stages[0].layers;
    const ops = (i: number) =>
      layers.find((l) => l.layerIndex === i)?.ops.map((o) => `${o.kind}:${o.name}`) ?? [];
    expect(layers.filter((l) => l.layerIndex !== null)).toHaveLength(48);
    for (const [owner, p1, p2] of [
      [6, 18, 30],
      [11, 23, 35],
      [17, 29, 41],
    ]) {
      expect(ops(p1)).toEqual(ops(p2));
      expect(ops(p1).filter((n) => !n.includes('loop_gate'))).toEqual(ops(owner));
      expect(ops(p1).filter((n) => n.includes('loop_gate'))).toHaveLength(10);
      expect(ops(owner).some((n) => n.includes('loop_gate'))).toBe(false);
    }
  });

  it('weights resident once, read 3× per decode step for the core (per-layer expert formats)', () => {
    const r = mini();
    const q = r.quant.quant;
    const read = weightBytesRead(r.model, q);
    const sum = (idx: number[]) => idx.reduce((s, i) => s + (read.get(i) ?? 0), 0);
    const core = sum(Array.from({ length: 12 }, (_, k) => 6 + k));
    const repeats = sum(Array.from({ length: 24 }, (_, k) => 18 + k));
    // Repeats read the owners' weights again plus their loop gates. One core layer's gates: 4 × 589,824 projection
    // weights + 4 message queries of h, bf16 (2 B); stored once per core layer, read by each of its 2 repeats.
    const gates = 12 * (4 * 589_824 + 4 * 2304) * 2;
    expect(repeats).toBe(2 * core + 2 * gates);
    // Expert formats follow the weight layer id: tail ids 20..23 are mxfp8 (W8A8), the rest nvfp4.
    const expertDtype = (i: number) => {
      const op = lowerModel(r.model, decodeCtx(q))
        .stages[0].layers.find((l) => l.layerIndex === i)
        ?.ops.find((o) => o.kind === 'gemm' && o.name.startsWith('moe.') && o.batch > 1);
      return op?.kind === 'gemm' ? op.weight.dtype : undefined;
    };
    expect([0, 19, 31, 43, 44, 47].map(expertDtype)).toEqual([
      'nvfp4',
      'nvfp4',
      'nvfp4',
      'nvfp4',
      'mxfp8',
      'mxfp8',
    ]);
    // Resident: the 24 distinct layers once (+ their gates), not 48 applications.
    const resident = stageWeightBytes(r.model, decodeCtx(q), 0);
    const plain = mapOk(miniWithLoop({ ...MINI_LOOP, num_passes: 1 })).model;
    expect(resident - stageWeightBytes(plain, decodeCtx(q), 0)).toBe(gates);
  });

  it('decode with one pass is faster than with three (fewer weight reads), same resident weights but the gates', () => {
    const r = mini();
    const one = mapOk(miniWithLoop({ ...MINI_LOOP, num_passes: 1 }));
    const hw: HardwareStack = { device: B200, topology: singleDevice(B200) };
    const workload = { batch: 1, promptLen: 8192, decodeContextLen: 8192 };
    const parallel = { tp: 1, pp: 1, dp: 1, ep: 1 };
    const t3 = simulate({ model: r.model, quant: r.quant.quant, parallel, workload, hardware: hw });
    const t1 = simulate({
      model: one.model,
      quant: one.quant.quant,
      parallel,
      workload,
      hardware: hw,
    });
    expect(t1.decode.tokensPerSec).toBeGreaterThan(1.3 * t3.decode.tokensPerSec);
    expect(t1.prefill.tokensPerSec).toBeGreaterThan(t3.prefill.tokensPerSec);
  });
});

describe('Inkling-2: simulate on B200 at 1k, 8k, 128k and 1M contexts', () => {
  const CONTEXTS = [1024, 8192, 131_072, 1 << 20];
  const ONE_B200: HardwareStack = { device: B200, topology: singleDevice(B200) };
  const HGX: HardwareStack = { device: B200, topology: HGX_B200_8 };

  it.each([
    [MINI, ONE_B200, { tp: 1, pp: 1, dp: 1, ep: 1 }],
    [MINI, HGX, { tp: 8, pp: 1, dp: 1, ep: 8 }],
    [SMALL, HGX, { tp: 8, pp: 1, dp: 1, ep: 8 }],
  ] as const)('%s: finite positive prefill and decode', (id, hardware, parallel) => {
    const r = mapOk(fixtureRepoFiles(id));
    for (const ctx of CONTEXTS) {
      const res = simulate({
        model: r.model,
        quant: r.quant.quant,
        parallel,
        workload: { batch: 1, promptLen: ctx, decodeContextLen: ctx },
        hardware,
      });
      for (const p of [res.prefill, res.decode]) {
        expect(Number.isFinite(p.tokensPerSec) && p.tokensPerSec > 0, `${id} @ ${ctx}`).toBe(true);
      }
    }
  });
});

// Loop gates (block `loop_gate`, docs/simulation-model.md §5 "Loop gates") and per-layer module formats
// (`QuantConfig.layerModules`, `layerContext`, `weightLayerIds`), with hand-derived params, FLOP and bytes.
// bf16 everywhere (2 B/element) unless a test says otherwise.

import { describe, expect, it } from 'vitest';
import { decoderLayer, decoderModel } from '../ir/builders';
import { asApplication, layerApplications, weightLayerIds } from '../ir/loop';
import { opBytes, opFlops } from '../ir/metrics';
import type { LoopGateBlock, ModelSpec, QuantConfig } from '../ir/model';
import type { GemmOp } from '../ir/ops';
import {
  activeParamsFirstPass,
  activeParamsPerToken,
  blockParams,
  countParams,
} from '../ir/params';
import { modelSpecErrors } from '../ir/validateModel';
import { stageWeightBytes } from '../engine/memory';
import { layerContext, lowerBlock, lowerModel, type LoweringContext } from './lower';

const BF16: QuantConfig = {
  weights: { dtype: 'bf16' },
  activations: 'bf16',
  kvCache: { dtype: 'bf16' },
};

/** Inkling-2-Mini's mixer gates: h 2304, rank 64, 3 gates, 2 message candidates. */
const GATE: LoopGateBlock = {
  kind: 'loop_gate',
  name: 'mixer_loop_gate',
  dim: 2304,
  rank: 64,
  gates: 3,
  messageCandidates: 2,
};

function ctx(phase: 'prefill' | 'decode', quant: QuantConfig = BF16): LoweringContext {
  return {
    phase,
    seqs: 2,
    qLen: phase === 'prefill' ? 64 : 1,
    kvLen: phase === 'prefill' ? 64 : 256,
    quant,
    parallel: { tp: 2, pp: 1, dp: 1, ep: 1 },
  };
}

/**
 * A 4-weight-layer looped model (h 128, GQA without RoPE, MoE 8 experts top-2), core [1, 3) × 3 passes, the repeats
 * with loop gates of rank 16 (3 + 1 gates, 2 candidates): applications ids 0, 1, 2, 1, 2, 1, 2, 3.
 */
function loopedWithGates(): ModelSpec {
  const loop = { coreStart: 1, coreEnd: 3, numPasses: 3 };
  return decoderModel({
    name: 'TINY_LOOP_GATE',
    hidden: 128,
    vocab: 1000,
    tieEmbeddings: false,
    layers: layerApplications(4, loop).map((app) =>
      asApplication(
        decoderLayer({
          hidden: 128,
          mixer: { kind: 'gqa', heads: 4, kvHeads: 2, headDim: 32, rope: false },
          ffn: { kind: 'moe', experts: 8, topK: 2, expertIntermediate: 64 },
          ...(app.pass > 0
            ? { loopGate: { rank: 16, mixerGates: 3, ffnGates: 1, messageCandidates: 2 } }
            : {}),
        }),
        app,
      ),
    ),
  });
}

describe('loop_gate params', () => {
  it('Inkling-2-Mini per core layer: 4 gates × (2h·r + 2·r·h) + 4 message queries of h = 2,368,512', () => {
    // 589,824 per gate (= the checkpoint's down [64, 4608] + forget, gain [2304, 64]); queries: the 4·h cross-pass
    // queries of the layer (`middle_cycle_cross_pass_{queries,kv_queries}` are 24 × h each over 12 layers).
    const mlpGate: LoopGateBlock = { ...GATE, name: 'ffn_loop_gate', gates: 1 };
    expect(blockParams(GATE) + blockParams(mlpGate)).toBe(4 * 589_824 + 4 * 2304);
    expect(blockParams({ ...GATE, messageCandidates: 0 })).toBe(3 * 589_824);
  });

  it('counted once per weight group although every repeat runs them; active counts include each run', () => {
    const m = loopedWithGates();
    const gates = 4 * (4 * 128 * 16) + 4 * 128; // one core layer's 4 gates + 4 queries
    // Weight layers: ids 0..3; the two core ids each own one gate set (in their repeats only).
    const plain = decoderModel({ ...m, layers: m.layers.slice(0, 3).concat(m.layers.slice(7)) });
    expect(countParams(m)).toBe(countParams(plain) + 2 * gates);
    // First pass: the owners only, which do not run the gates.
    expect(activeParamsFirstPass(m)).toBe(activeParamsPerToken(plain));
    // Effective: 4 repeats (2 ids × 2 later passes), each with its active layer params and its gates.
    expect(activeParamsPerToken(m) - activeParamsFirstPass(m)).toBe(
      m.layers
        .slice(3, 7)
        .reduce((s, l) => s + l.blocks.reduce((p, b) => p + blockParams(b), 0), 0) -
        4 * (8 - 2) * 3 * 128 * 64, // inactive experts of the 4 repeats
    );
  });
});

describe('loop_gate lowering', () => {
  it('op order: message read, norms, down, forget_gain, mix', () => {
    expect(lowerBlock(GATE, ctx('decode')).map((o) => o.name)).toEqual([
      'mixer_loop_gate.message_read',
      'mixer_loop_gate.norm',
      'mixer_loop_gate.down',
      'mixer_loop_gate.forget_gain',
      'mixer_loop_gate.mix',
    ]);
    expect(
      lowerBlock({ ...GATE, messageCandidates: 0 }, ctx('decode')).map((o) => o.name),
    ).not.toContain('mixer_loop_gate.message_read');
  });

  it('prefill, T = 128, replicated at tp 2: shapes, FLOP and bytes by hand', () => {
    const T = 128;
    const h = 2304;
    const ops = lowerBlock(GATE, ctx('prefill'));
    const [read, norm, down, up, mix] = ops;
    expect(down).toMatchObject({ kind: 'gemm', batch: 3, m: T, n: 64, k: 2 * h });
    expect(up).toMatchObject({ kind: 'gemm', batch: 3, m: T, n: 2 * h, k: 64, outParts: [h, h] });
    expect((down as GemmOp).weight).toEqual({ dtype: 'bf16' }); // residual_mixer: highPrecision
    expect(opFlops(down)).toBe(2 * 3 * T * 64 * 2 * h);
    expect(opBytes(down).weightBytes).toBe(3 * 2 * h * 64 * 2);
    expect(opBytes(up).weightBytes).toBe(3 * 64 * 2 * h * 2);
    // Message read: 3 queries over 2 candidates read once; output 3·T·h.
    expect(read).toMatchObject({ fn: 'residual_mix', elems: 3 * T * h, flopsPerElem: 12 });
    expect(opBytes(read)).toMatchObject({
      activationReadBytes: 2 * T * h * 2,
      activationWriteBytes: 3 * T * h * 2,
      weightBytes: 3 * h * 2,
    });
    expect(norm).toMatchObject({ fn: 'rmsnorm', elems: 4 * T * h, weightBytes: 0 });
    expect(mix).toMatchObject({ fn: 'loop_gate_mix', elems: 3 * T * h, flopsPerElem: 14 });
    expect(opBytes(mix)).toMatchObject({
      activationReadBytes: 10 * T * h * 2,
      activationWriteBytes: 3 * T * h * 2,
    });
  });

  it('keeps no sequence state; resident bytes = its weight bytes (2 GEMMs + queries)', () => {
    const m = loopedWithGates();
    const owner = m.layers[1];
    const repeat = m.layers[3];
    expect(repeat.weightsFromLayer).toBe(1);
    expect(repeat.blocks.filter((b) => b.kind === 'loop_gate').map((b) => b.name)).toEqual([
      'mixer_loop_gate',
      'ffn_loop_gate',
    ]);
    expect(owner.blocks.some((b) => b.kind === 'loop_gate')).toBe(false);
    // Gates sit right before each pre-norm, after the residual add of the sublayer before.
    const names = repeat.blocks.map((b) => b.name);
    expect(names.indexOf('mixer_loop_gate')).toBe(names.indexOf('input_norm') - 1);
    expect(names.indexOf('ffn_loop_gate')).toBe(names.indexOf('ffn_norm') - 1);
    expect(modelSpecErrors(m)).toEqual([]);
  });

  it('gates only in passes ≥ 2: ops of a repeat = ops of its owner + the gate ops', () => {
    const m = loopedWithGates();
    const layers = lowerModel(m, { ...ctx('decode'), parallel: { tp: 1, pp: 1, dp: 1, ep: 1 } })
      .stages[0].layers;
    const ops = (i: number) => layers.find((l) => l.layerIndex === i)?.ops.map((o) => o.name) ?? [];
    const gateOps = ops(3).filter((n) => n.includes('loop_gate'));
    expect(gateOps).toHaveLength(10); // per block: message read, norm, down, forget_gain, mix
    expect(ops(1).some((n) => n.includes('loop_gate'))).toBe(false);
    expect(ops(3).filter((n) => !n.includes('loop_gate'))).toEqual(ops(1));
  });

  it('modelSpecErrors: dim must equal hidden, rank and gates positive integers', () => {
    const m = loopedWithGates();
    const bad: LoopGateBlock = { ...GATE, dim: 100, rank: 0, gates: 1.5, messageCandidates: -1 };
    const broken = {
      ...m,
      layers: m.layers.map((l, i) => (i === 3 ? { ...l, blocks: [...l.blocks, bad] } : l)),
    };
    const errors = modelSpecErrors(broken).join('\n');
    expect(errors).toContain('dim 100 must equal hidden 128');
    expect(errors).toContain('rank 0 must be a positive integer');
    expect(errors).toContain('gates 1.5 must be a positive integer');
    expect(errors).toContain('messageCandidates -1 must be an integer ≥ 0');
  });
});

describe('per-layer module formats (QuantConfig.layerModules)', () => {
  const MXFP8_EXPERTS: QuantConfig = {
    ...BF16,
    weights: { dtype: 'nvfp4' },
    layerModules: [
      {
        layers: { from: 2, to: 4 },
        modules: { routed_experts: { weights: { dtype: 'mxfp8' }, gemmInput: 'mxfp8' } },
      },
    ],
  };

  it('weightLayerIds: the checkpoint layer id of every application', () => {
    expect(weightLayerIds(loopedWithGates())).toEqual([0, 1, 2, 1, 2, 1, 2, 3]);
    const mini = decoderModel({
      name: 'ids',
      hidden: 8,
      vocab: 8,
      tieEmbeddings: false,
      layers: layerApplications(24, { coreStart: 6, coreEnd: 18, numPasses: 3 }).map((a) =>
        asApplication({ name: 'x', blocks: [] }, a),
      ),
    });
    const ids = weightLayerIds(mini);
    expect(ids).toHaveLength(48);
    expect([ids[18], ids[30], ids[42], ids[47]]).toEqual([6, 6, 18, 23]);
  });

  it('layerContext: the same ctx object without a matching entry, merged modules with one', () => {
    const c = ctx('decode', MXFP8_EXPERTS);
    expect(layerContext(c, 1)).toBe(c);
    const plain = ctx('decode');
    expect(layerContext(plain, 3)).toBe(plain);
    const l3 = layerContext(c, 3);
    expect(l3.quant.modules?.routed_experts).toEqual({
      weights: { dtype: 'mxfp8' },
      gemmInput: 'mxfp8',
    });
    // A later entry wins.
    const twice = layerContext(
      ctx('decode', {
        ...MXFP8_EXPERTS,
        layerModules: [
          ...(MXFP8_EXPERTS.layerModules ?? []),
          {
            layers: { from: 3, to: 4 },
            modules: { routed_experts: { weights: { dtype: 'bf16' } } },
          },
        ],
      }),
      3,
    );
    expect(twice.quant.modules?.routed_experts).toEqual({ weights: { dtype: 'bf16' } });
  });

  it('lowering and resident bytes follow each application’s weight layer id', () => {
    const m = loopedWithGates();
    const c = { ...ctx('decode', MXFP8_EXPERTS), parallel: { tp: 1, pp: 1, dp: 1, ep: 1 } };
    const layers = lowerModel(m, c).stages[0].layers;
    const expertDtype = (i: number) => {
      const op = layers
        .find((l) => l.layerIndex === i)
        ?.ops.find((o) => o.kind === 'gemm' && o.name.startsWith('moe.') && o.batch > 1);
      return op?.kind === 'gemm' ? op.weight.dtype : undefined;
    };
    // Applications 0..7 are ids 0, 1, 2, 1, 2, 1, 2, 3: ids 2 and 3 are mxfp8.
    expect([0, 1, 2, 3, 4, 5, 6, 7].map(expertDtype)).toEqual([
      'nvfp4',
      'nvfp4',
      'mxfp8',
      'nvfp4',
      'mxfp8',
      'nvfp4',
      'mxfp8',
      'mxfp8',
    ]);
    // Resident: one nvfp4 set less and one mxfp8 set more than all-nvfp4, per mxfp8 weight layer (ids 2 and 3).
    const allFp4 = { ...c, quant: { ...MXFP8_EXPERTS, layerModules: undefined } };
    const expertsPerLayer = 8 * 3 * 128 * 64;
    const fp8 = 8.25 / 8;
    const fp4 = 4.5 / 8;
    expect(stageWeightBytes(m, c, 0) - stageWeightBytes(m, allFp4, 0)).toBeCloseTo(
      2 * expertsPerLayer * (fp8 - fp4),
      6,
    );
  });
});

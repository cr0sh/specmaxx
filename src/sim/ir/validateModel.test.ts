import { describe, expect, it } from 'vitest';
import { decoderLayer, decoderModel, type HcPreParams, type MixerParams } from './builders';
import type { IndexerSpec, LayerSpec, ModelSpec } from './model';
import { TINY_LOOPED } from '../models/referenceLooped';
import { modelSpecErrors } from './validateModel';
import { REF_DENSE_8B, TINY_HC_NGRAM, TINY_HYBRID, TINY_MLA_SPARSE } from '../models/reference';

const INDEXER: IndexerSpec = { heads: 2, headDim: 16, topK: 32 };

/** An MLA mixer of a tiny test model (rkv 64, dr 16), with optional sparse selection and latent source. */
function mla(extra: Partial<Extract<MixerParams, { kind: 'mla' }>> = {}): MixerParams {
  return {
    kind: 'mla',
    heads: 4,
    qLoraRank: 64,
    kvLoraRank: 64,
    qkNopeDim: 32,
    qkRopeDim: 16,
    vHeadDim: 32,
    ...extra,
  };
}

/** A tiny CSA mixer (hd 64, window 16) with an optional global branch. */
function csa(global?: Extract<MixerParams, { kind: 'csa' }>['global']): MixerParams {
  return {
    kind: 'csa',
    heads: 4,
    headDim: 64,
    ropeDim: 16,
    qLoraRank: 64,
    outGroups: 2,
    outLoraRank: 32,
    windowTokens: 16,
    ...(global !== undefined ? { global } : {}),
  };
}

/** A model of one layer per mixer (hidden 128, dense ffn 256). */
function model(mixers: MixerParams[], extra: Partial<ModelSpec> = {}): ModelSpec {
  return {
    ...decoderModel({
      name: 'test',
      hidden: 128,
      vocab: 100,
      tieEmbeddings: true,
      layers: mixers.map((mixer, i) =>
        decoderLayer({
          name: `layer.${i}`,
          hidden: 128,
          mixer,
          ffn: { kind: 'dense', intermediate: 256 },
        }),
      ),
    }),
    ...extra,
  };
}

describe('modelSpecErrors', () => {
  it('accepts the reference models', () => {
    for (const m of [REF_DENSE_8B, TINY_HYBRID, TINY_MLA_SPARSE])
      expect(modelSpecErrors(m)).toEqual([]);
  });

  it('lookup head rows match the head count, use positive safe integers and fit in the table', () => {
    const errors = (headRows: number[]) =>
      modelSpecErrors({
        ...TINY_HC_NGRAM,
        layers: TINY_HC_NGRAM.layers.map((layer) => ({
          ...layer,
          blocks: layer.blocks.map((b) => (b.kind === 'ngram_embedding' ? { ...b, headRows } : b)),
        })),
      });
    expect(errors([249, 250, 250, 251])).toEqual([]);
    for (const headRows of [
      [1],
      [0, 1, 1, 1],
      [-1, 1, 1, 1],
      [1.5, 1, 1, 1],
      [Infinity, 1, 1, 1],
      [Number.MAX_SAFE_INTEGER + 1, 1, 1, 1],
      [1000, 1, 1, 1],
    ]) {
      expect(
        errors(headRows).some((e) =>
          e.includes('headRows must contain rowsPerToken positive row counts'),
        ),
      ).toBe(true);
    }
  });

  it('MLA kvCacheFromLayer: earlier owner with the same rkv and dr (Mistral Large 4)', () => {
    expect(modelSpecErrors(model([mla(), mla({ kvCacheFromLayer: 0 })]))).toEqual([]);
    expect(modelSpecErrors(model([mla({ kvCacheFromLayer: 1 }), mla()]))[0]).toMatch(
      /layer 0: .*earlier layer/,
    );
    expect(modelSpecErrors(model([mla(), mla({ kvCacheFromLayer: 0, qkRopeDim: 0 })]))[0]).toMatch(
      /layer 1: .*rkv/,
    );
    // a consumer cannot be a source
    const chain = model([mla(), mla({ kvCacheFromLayer: 0 }), mla({ kvCacheFromLayer: 1 })]);
    expect(modelSpecErrors(chain)[0]).toMatch(/layer 2: .*does not own/);
    const gqa: MixerParams = { kind: 'gqa', heads: 4, kvHeads: 2, headDim: 32 };
    expect(modelSpecErrors(model([gqa, mla({ kvCacheFromLayer: 0 })]))[0]).toMatch(
      /no mla_attention/,
    );
  });

  it("'reuse' needs an earlier indexer of the same kind (GLM-5.3 shared indexer)", () => {
    const own = mla({ sparse: { kind: 'indexer', indexer: INDEXER } });
    const reuse = mla({ sparse: { kind: 'reuse', topK: 32 } });
    expect(modelSpecErrors(model([own, reuse, reuse]))).toEqual([]);
    expect(modelSpecErrors(model([reuse, own]))[0]).toMatch(
      /layer 0: .*no earlier layer runs an indexer/,
    );
    const gqaOwn: MixerParams = {
      kind: 'gqa',
      heads: 4,
      kvHeads: 2,
      headDim: 32,
      sparse: { kind: 'indexer', indexer: INDEXER },
    };
    expect(modelSpecErrors(model([gqaOwn, reuse]))[0]).toMatch(/layer 1: .*not compatible/);
  });

  it('CSA: compressed-cache source and reuse need the same compress ratio (DeepSeek-V4.1)', () => {
    const ownIx = {
      kind: 'indexer',
      indexer: { ...INDEXER, keyPoolTokens: 2, keyInputDim: 64 },
    } as const;
    const layers = [
      csa(),
      csa({ compressRatio: 2, selection: ownIx }),
      csa({ compressRatio: 2, kvCacheFromLayer: 1, selection: { kind: 'reuse', topK: 32 } }),
      csa({
        compressRatio: 1,
        selection: { kind: 'indexer', indexer: { ...INDEXER, keyInputDim: 64 } },
      }),
      csa({
        compressRatio: 1,
        kvCacheFromLayer: 3,
        selection: { kind: 'indexer', indexer: { ...INDEXER, ownsKeys: false, maxScoredKeys: 64 } },
      }),
    ];
    expect(modelSpecErrors(model(layers))).toEqual([]);
    const badRatio = [
      ...layers.slice(0, 2),
      csa({ compressRatio: 1, kvCacheFromLayer: 1, selection: { kind: 'reuse', topK: 32 } }),
    ];
    const errors = modelSpecErrors(model(badRatio));
    expect(
      errors.some((e) => /layer 2: global.kvCacheFromLayer 1 has compress ratio/.test(e)),
    ).toBe(true);
    expect(errors.some((e) => /layer 2: reuses the top-k of layer 1/.test(e))).toBe(true);
    expect(
      modelSpecErrors(
        model([csa(), csa({ compressRatio: 2, kvCacheFromLayer: 0, selection: ownIx })]),
      )[0],
    ).toMatch(/no csa global branch/);
  });

  it('ownsKeys false needs an earlier key owner with the same key shape', () => {
    const foreign = mla({ sparse: { kind: 'indexer', indexer: { ...INDEXER, ownsKeys: false } } });
    expect(modelSpecErrors(model([foreign]))[0]).toMatch(/no earlier layer owns indexer keys/);
    const owner = mla({ sparse: { kind: 'indexer', indexer: { ...INDEXER, headDim: 32 } } });
    expect(modelSpecErrors(model([owner, foreign]))[0]).toMatch(/headDim or keyPoolTokens differ/);
  });

  it('gateRank iff kda, and kda needs outputGate', () => {
    const kda = (extra: object): MixerParams => ({
      kind: 'linear',
      variant: 'kda',
      qkHeads: 2,
      vHeads: 2,
      keyDim: 32,
      valueDim: 32,
      outputGate: true,
      gateRank: 32,
      ...extra,
    });
    expect(modelSpecErrors(model([kda({})]))).toEqual([]);
    expect(modelSpecErrors(model([kda({ gateRank: undefined })]))[0]).toMatch(/gateRank/);
    expect(modelSpecErrors(model([kda({ variant: 'gated_delta_net' })]))[0]).toMatch(/gateRank/);
    expect(modelSpecErrors(model([kda({ outputGate: false })]))[0]).toMatch(/outputGate/);
  });

  it('Mamba-2 chunkTokens must be a positive integer; relu2 must be ungated (Nemotron-H)', () => {
    const mamba = (chunkTokens?: number): MixerParams => ({
      kind: 'linear',
      variant: 'mamba2',
      qkHeads: 1,
      vHeads: 2,
      keyDim: 32,
      valueDim: 32,
      outputGate: true,
      ...(chunkTokens === undefined ? {} : { chunkTokens }),
    });
    expect(modelSpecErrors(model([mamba(), mamba(128)]))).toEqual([]);
    expect(modelSpecErrors(model([mamba(0)]))[0]).toMatch(
      /layer 0 linear_attn: chunkTokens 0 must be a positive integer/,
    );
    expect(modelSpecErrors(model([mamba(1.5)]))[0]).toMatch(/chunkTokens 1.5/);
    const relu2 = (gated: boolean): ModelSpec =>
      decoderModel({
        name: 'relu2',
        hidden: 128,
        vocab: 10,
        tieEmbeddings: true,
        layers: [
          decoderLayer({
            hidden: 128,
            mixer: mamba(),
            ffn: {
              kind: 'moe',
              experts: 4,
              topK: 2,
              expertIntermediate: 64,
              gated,
              activation: 'relu2',
            },
          }),
        ],
      });
    expect(modelSpecErrors(relu2(false))).toEqual([]);
    expect(modelSpecErrors(relu2(true))).toEqual([
      'layer 0 moe: activation relu2 needs gated false',
    ]);
  });

  it('MoE latentDim must be a positive integer; the builder adds it only when given', () => {
    const moeModel = (latentDim?: number): ModelSpec =>
      decoderModel({
        name: 'moe',
        hidden: 128,
        vocab: 10,
        tieEmbeddings: true,
        layers: [
          decoderLayer({
            hidden: 128,
            mixer: { kind: 'gqa', heads: 4, kvHeads: 2, headDim: 32 },
            ffn: {
              kind: 'moe',
              experts: 4,
              topK: 2,
              expertIntermediate: 64,
              ...(latentDim === undefined ? {} : { latentDim }),
            },
          }),
        ],
      });
    expect(modelSpecErrors(moeModel())).toEqual([]);
    expect(modelSpecErrors(moeModel(64))).toEqual([]);
    expect(modelSpecErrors(moeModel(0))[0]).toMatch(/latentDim 0 must be a positive integer/);
    expect(modelSpecErrors(moeModel(31.5))[0]).toMatch(/latentDim 31.5 must be a positive integer/);
    const moeBlock = (m: ModelSpec) => m.layers[0].blocks.find((b) => b.kind === 'moe');
    expect(moeBlock(moeModel())).not.toHaveProperty('latentDim');
    expect(moeBlock(moeModel(64))).toHaveProperty('latentDim', 64);
  });

  it('MoE latentNorm needs latentDim and excludes expertOutputNorm; the builder adds it only when true', () => {
    const moeModel = (extra: {
      latentDim?: number;
      latentNorm?: boolean;
      expertOutputNorm?: boolean;
    }): ModelSpec =>
      decoderModel({
        name: 'moe',
        hidden: 128,
        vocab: 10,
        tieEmbeddings: true,
        layers: [
          decoderLayer({
            hidden: 128,
            mixer: { kind: 'gqa', heads: 4, kvHeads: 2, headDim: 32 },
            ffn: { kind: 'moe', experts: 4, topK: 2, expertIntermediate: 64, ...extra },
          }),
        ],
      });
    expect(modelSpecErrors(moeModel({ latentDim: 64, latentNorm: true }))).toEqual([]);
    expect(modelSpecErrors(moeModel({ latentNorm: true }))[0]).toMatch(
      /latentNorm needs latentDim/,
    );
    expect(
      modelSpecErrors(moeModel({ latentDim: 64, latentNorm: true, expertOutputNorm: true }))[0],
    ).toMatch(/latentNorm and expertOutputNorm cannot both be set/);
    const moeBlock = (m: ModelSpec) => m.layers[0].blocks.find((b) => b.kind === 'moe');
    expect(moeBlock(moeModel({ latentDim: 64, latentNorm: false }))).not.toHaveProperty(
      'latentNorm',
    );
    expect(moeBlock(moeModel({ latentDim: 64, latentNorm: true }))).toHaveProperty(
      'latentNorm',
      true,
    );
  });

  it('hc blocks and n-gram width must match residualStreams · hidden', () => {
    const pre: HcPreParams = {
      normGamma: false,
      projections: [],
      sinkhornIters: 20,
      vectorParams: 0,
    };
    const layer = decoderLayer({
      hidden: 128,
      mixer: { kind: 'gqa', heads: 4, kvHeads: 2, headDim: 32 },
      ffn: { kind: 'dense', intermediate: 256 },
      residual: { kind: 'hyper', streams: 4, pre, mixesStreams: true, subNorms: true },
      ngram: {
        tableRows: 10,
        rowDim: 8,
        rowsPerToken: 2,
        projections: [],
        outputDim: 512,
        vectorParams: 0,
      },
    });
    const base = { name: 'hc', hidden: 128, vocab: 10, tieEmbeddings: true, layers: [layer] };
    expect(modelSpecErrors(decoderModel({ ...base, residualStreams: 4 }))).toEqual([]);
    const errors = modelSpecErrors(decoderModel(base));
    expect(errors.filter((e) => /residualStreams 1 × hidden 128/.test(e))).toHaveLength(4);
    expect(errors.some((e) => /outputDim 512 must equal residualStreams·hidden 128/.test(e))).toBe(
      true,
    );
  });
});

describe('weightsFromLayer (looped layers)', () => {
  /** TINY_LOOPED with layer `i` replaced by `patch(layer)`. */
  const patched = (i: number, patch: (l: LayerSpec) => LayerSpec): ModelSpec => ({
    ...TINY_LOOPED,
    layers: TINY_LOOPED.layers.map((l, j) => (j === i ? patch(l) : l)),
  });

  it('a looped model built by layerApplications is valid', () => {
    expect(modelSpecErrors(TINY_LOOPED)).toEqual([]);
  });

  it('a forward or self reference is rejected', () => {
    expect(modelSpecErrors(patched(1, (l) => ({ ...l, weightsFromLayer: 3 })))).toContain(
      'layer 1: weightsFromLayer 3 must be an earlier layer index',
    );
    expect(modelSpecErrors(patched(3, (l) => ({ ...l, weightsFromLayer: 3 })))).toContain(
      'layer 3: weightsFromLayer 3 must be an earlier layer index',
    );
    expect(modelSpecErrors(patched(3, (l) => ({ ...l, weightsFromLayer: 0.5 })))).toContain(
      'layer 3: weightsFromLayer 0.5 must be an earlier layer index',
    );
  });

  it('a chain (pointing at a layer that itself re-uses weights) is rejected', () => {
    // Layer 5 (layer.1.pass2) pointing at layer 3 (layer.1.pass1) instead of the owner 1.
    expect(modelSpecErrors(patched(5, (l) => ({ ...l, weightsFromLayer: 3 })))).toEqual([
      "layer 5: weightsFromLayer 3 does not own its weights (it uses layer 1's): point at the owner",
    ]);
  });

  it('an owner with other weight shapes is rejected', () => {
    // Layer 3 (a MoE core layer) pointing at layer 0 (dense ffn `mlp`): the owner's mlp is missing.
    expect(modelSpecErrors(patched(3, (l) => ({ ...l, weightsFromLayer: 0 })))).toEqual([
      "layer 3: weightsFromLayer 0: the owner's mlp block mlp#0 is missing",
    ]);
    // Same block name, other shape: a repeat whose MoE has 4 experts instead of 8.
    const smaller = patched(3, (l) => ({
      ...l,
      blocks: l.blocks.map((b) => (b.kind === 'moe' ? { ...b, experts: 4 } : b)),
    }));
    expect(modelSpecErrors(smaller)).toEqual([
      "layer 3: weightsFromLayer 1: moe block moe#0 differs from the owner's moe",
    ]);
  });

  it('repeats may carry extra blocks the owner does not run (a loop gate), equal across repeats', () => {
    const gate = (dim: number) => ({
      kind: 'short_conv' as const,
      name: 'loop_gate',
      dim,
      kernel: 4,
    });
    const withGate = (dimAt5: number): ModelSpec => ({
      ...TINY_LOOPED,
      layers: TINY_LOOPED.layers.map((l, j) =>
        l.weightsFromLayer === undefined
          ? l
          : { ...l, blocks: [gate(j === 5 ? dimAt5 : 128), ...l.blocks] },
      ),
    });
    expect(modelSpecErrors(withGate(128))).toEqual([]);
    expect(modelSpecErrors(withGate(64))).toEqual([
      "layer 5: weightsFromLayer 1: short_conv block loop_gate#0 differs from layer 3's",
    ]);
  });

  it('draft layers may not re-use weights', () => {
    const model: ModelSpec = {
      ...REF_DENSE_8B,
      draft: {
        kind: 'mtp',
        layers: [{ ...REF_DENSE_8B.layers[0], name: 'mtp.0', weightsFromLayer: 0 }],
        hiddenProj: true,
      },
    };
    expect(modelSpecErrors(model)).toEqual([
      'draft mtp.0: weightsFromLayer is only supported on target layers',
    ]);
  });
});

import { describe, expect, it } from 'vitest';
import {
  applicationName,
  asApplication,
  distinctWeightLayers,
  blockKeys,
  layerApplications,
  validateLoopConfig,
  weightGroupBlocks,
  weightGroups,
  weightOwner,
} from './loop';
import { lowerModel, type LoweringContext } from '../lower/lower';
import { opBytes, opFlops } from './metrics';
import type { QuantConfig } from './model';
import { TINY_LOOP, TINY_LOOPED, tinyLooped } from '../models/referenceLooped';

const BF16: QuantConfig = {
  weights: { dtype: 'bf16' },
  activations: 'bf16',
  kvCache: { dtype: 'bf16' },
};

describe('layerApplications', () => {
  it('Inkling-2-Mini-like loop (24 layers, core [6, 18) × 3): 48 applications, weights from the first pass', () => {
    const apps = layerApplications(24, { coreStart: 6, coreEnd: 18, numPasses: 3 });
    // applications = coreStart + passes·(coreEnd − coreStart) + (n − coreEnd) = 6 + 3·12 + 6 = 48
    expect(apps).toHaveLength(48);
    const range = (a: number, b: number): number[] =>
      Array.from({ length: b - a }, (_, i) => a + i);
    expect(apps.map((a) => a.layerId)).toEqual([
      ...range(0, 6),
      ...range(6, 18),
      ...range(6, 18),
      ...range(6, 18),
      ...range(18, 24),
    ]);
    expect(apps.map((a) => a.index)).toEqual(range(0, 48));
    // Pass 0 owns its weights; pass 1 starts at index 18, pass 2 at 30, both pointing at index 6 (no chain).
    expect(apps[6]).toEqual({ layerId: 6, pass: 0, index: 6 });
    expect(apps[18]).toEqual({ layerId: 6, pass: 1, index: 18, weightsFromLayer: 6 });
    expect(apps[30]).toEqual({ layerId: 6, pass: 2, index: 30, weightsFromLayer: 6 });
    expect(apps[41]).toEqual({ layerId: 17, pass: 2, index: 41, weightsFromLayer: 17 });
    expect(apps[42]).toEqual({ layerId: 18, pass: 0, index: 42 });
    // Owners: everything outside the core plus pass 0 of the core.
    expect(apps.filter((a) => a.weightsFromLayer === undefined)).toHaveLength(24);
    for (const a of apps) {
      if (a.weightsFromLayer !== undefined)
        expect(apps[a.weightsFromLayer].layerId).toBe(a.layerId);
    }
  });

  it('no loop and numPasses 1 give ids 0..n−1 with no weightsFromLayer key at all', () => {
    const plain = layerApplications(5);
    expect(plain).toStrictEqual([0, 1, 2, 3, 4].map((i) => ({ layerId: i, pass: 0, index: i })));
    expect(layerApplications(5, { coreStart: 1, coreEnd: 3, numPasses: 1 })).toStrictEqual(plain);
    expect(layerApplications(0)).toEqual([]);
  });

  it('a core that reaches the last layer or starts at the first works', () => {
    expect(
      layerApplications(3, { coreStart: 0, coreEnd: 3, numPasses: 2 }).map((a) => a.layerId),
    ).toEqual([0, 1, 2, 0, 1, 2]);
    expect(
      layerApplications(3, { coreStart: 2, coreEnd: 3, numPasses: 3 }).map(
        (a) => a.weightsFromLayer,
      ),
    ).toEqual([undefined, undefined, undefined, 2, 2]);
  });

  it('bad loops are validation errors, and layerApplications throws on them', () => {
    expect(validateLoopConfig(24, { coreStart: 6, coreEnd: 18, numPasses: 3 })).toEqual([]);
    expect(validateLoopConfig(24, { coreStart: 6, coreEnd: 25, numPasses: 3 })).toEqual([
      'loop core [6, 25) must be a non-empty range inside [0, 24)',
    ]);
    expect(validateLoopConfig(24, { coreStart: 6, coreEnd: 6, numPasses: 3 })).toHaveLength(1);
    expect(validateLoopConfig(24, { coreStart: -1, coreEnd: 6, numPasses: 3 })).toHaveLength(1);
    expect(validateLoopConfig(24, { coreStart: 1.5, coreEnd: 6, numPasses: 3 })).toEqual([
      'loop core [1.5, 6) must be integer layer ids',
    ]);
    expect(validateLoopConfig(24, { coreStart: 6, coreEnd: 18, numPasses: 0 })).toEqual([
      'loop numPasses 0 must be an integer ≥ 1',
    ]);
    expect(validateLoopConfig(24, { coreStart: 6, coreEnd: 18, numPasses: 2.5 })).toHaveLength(1);
    expect(() => layerApplications(24, { coreStart: 6, coreEnd: 30, numPasses: 3 })).toThrow(
      /non-empty range/,
    );
    expect(() => layerApplications(-1)).toThrow(/numLayers/);
  });
});

describe('applications as layers', () => {
  it('names: layer.<id> for pass 0, layer.<id>.pass<k> later', () => {
    expect(applicationName({ layerId: 6, pass: 0, index: 6 })).toBe('layer.6');
    expect(applicationName({ layerId: 6, pass: 2, index: 30, weightsFromLayer: 6 })).toBe(
      'layer.6.pass2',
    );
    expect(TINY_LOOPED.layers.map((l) => l.name)).toEqual([
      'layer.0',
      'layer.1',
      'layer.2',
      'layer.1.pass1',
      'layer.2.pass1',
      'layer.1.pass2',
      'layer.2.pass2',
      'layer.3',
      'layer.4',
    ]);
  });

  it('asApplication keeps an owner layer as it is and marks a repeat', () => {
    const layer = TINY_LOOPED.layers[1];
    expect(asApplication(layer, { layerId: 1, pass: 0, index: 1 })).toStrictEqual(layer);
    expect(
      asApplication(layer, { layerId: 1, pass: 1, index: 3, weightsFromLayer: 1 }),
    ).toStrictEqual({ ...layer, name: 'layer.1.pass1', weightsFromLayer: 1 });
  });

  it('numPasses 1 builds a model identical to the non-looped build (existing results stay bit for bit)', () => {
    expect(tinyLooped({ ...TINY_LOOP, numPasses: 1 })).toStrictEqual(tinyLooped());
    expect(tinyLooped().layers.some((l) => 'weightsFromLayer' in l)).toBe(false);
  });

  it('weightOwner, distinctWeightLayers and weightGroups', () => {
    expect(TINY_LOOPED.layers.map((_, i) => weightOwner(TINY_LOOPED, i))).toEqual([
      0, 1, 2, 1, 2, 1, 2, 7, 8,
    ]);
    expect(distinctWeightLayers(TINY_LOOPED)).toBe(5);
    expect(distinctWeightLayers(tinyLooped())).toBe(5);
    // Whole model: one group per owner, in order of first member.
    expect([...weightGroups(TINY_LOOPED)]).toEqual([
      [0, [0]],
      [1, [1, 3, 5]],
      [2, [2, 4, 6]],
      [7, [7]],
      [8, [8]],
    ]);
    // Range [4, 9) (a pp-2 stage; owners 1, 2 before it): their repeats in the range form the groups.
    expect([...weightGroups(TINY_LOOPED, 4, 9)]).toEqual([
      [2, [4, 6]],
      [1, [5]],
      [7, [7]],
      [8, [8]],
    ]);
    // Without a loop: one single-layer group per layer.
    expect([...weightGroups(tinyLooped()).values()]).toEqual([[0], [1], [2], [3], [4]]);
  });

  it('weightGroupBlocks: the distinct blocks of a group, by key; a block only repeats run joins once', () => {
    const owner = TINY_LOOPED.layers[1];
    expect(blockKeys(owner)).toEqual(owner.blocks.map((b) => `${b.name}#0`));
    // Owner and repeats have the same blocks: the group is the owner's blocks.
    expect(weightGroupBlocks(TINY_LOOPED, [1, 3, 5])).toEqual(
      owner.blocks.map((block) => ({ layerIndex: 1, block })),
    );
    // A stand-in for a loop gate: an extra block on the repeats only, counted once, from the first repeat.
    const gate = { kind: 'short_conv' as const, name: 'loop_gate', dim: 128, kernel: 4 };
    const model = {
      ...TINY_LOOPED,
      layers: TINY_LOOPED.layers.map((l) =>
        l.weightsFromLayer === undefined ? l : { ...l, blocks: [gate, ...l.blocks] },
      ),
    };
    expect(weightGroupBlocks(model, [1, 3, 5])).toEqual([
      ...owner.blocks.map((block) => ({ layerIndex: 1, block })),
      { layerIndex: 3, block: gate },
    ]);
  });
});

describe('lowering a looped model: every application runs and reads its weights', () => {
  const ctx: LoweringContext = {
    phase: 'decode',
    seqs: 1,
    qLen: 1,
    kvLen: 64,
    quant: BF16,
    parallel: { tp: 1, pp: 1, dp: 1, ep: 1 },
  };
  const layerWeightBytes = (model = TINY_LOOPED): number[] =>
    lowerModel(model, ctx)
      .stages[0].layers.filter((l) => l.layerIndex !== null)
      .map((l) => l.ops.reduce((sum, op) => sum + opBytes(op).weightBytes, 0));
  const layerFlops = (model = TINY_LOOPED): number[] =>
    lowerModel(model, ctx)
      .stages[0].layers.filter((l) => l.layerIndex !== null)
      .map((l) => l.ops.reduce((sum, op) => sum + opFlops(op), 0));

  it('ops of each pass equal the first pass (same op count, FLOPs and weight bytes read)', () => {
    const layers = lowerModel(TINY_LOOPED, ctx).stages[0].layers.filter(
      (l) => l.layerIndex !== null,
    );
    expect(layers).toHaveLength(9);
    for (const [owner, repeats] of [
      [1, [3, 5]],
      [2, [4, 6]],
    ] as const) {
      for (const r of repeats) {
        expect(layers[r].ops.length).toBe(layers[owner].ops.length);
        expect(layerFlops()[r]).toBe(layerFlops()[owner]);
        expect(layerWeightBytes()[r]).toBe(layerWeightBytes()[owner]);
      }
    }
  });

  it('a one-token decode step reads the core weights numPasses times (no on-chip caching across passes)', () => {
    const looped = layerWeightBytes();
    const plain = layerWeightBytes(tinyLooped());
    const sum = (xs: number[]): number => xs.reduce((a, b) => a + b, 0);
    const core = plain[1] + plain[2];
    // Formula: W_read = Σ_{owners} W_read + (P − 1)·Σ_{core} W_read, P = 3
    expect(sum(looped)).toBe(sum(plain) + 2 * core);
    expect(core).toBeGreaterThan(0);
  });
});

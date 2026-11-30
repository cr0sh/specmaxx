/**
 * Looped transformers: a "core" range of decoder layers runs several times (passes) with SHARED weights, as in
 * Inkling-2-Mini (`text_config.loop_config`: core layers 6..17 of 24 run 3 times). The IR lists every layer
 * APPLICATION in execution order in `ModelSpec.layers`; passes 2..P point at the weights of pass 1 through
 * `LayerSpec.weightsFromLayer`. So lowering, pipeline staging, KV sizing and the per-op weight reads need nothing
 * special (every application is a normal layer), and only parameter counts and resident weight bytes look at the
 * weight owner. Pure; no unit beyond counts and indices. See docs/simulation-model.md §2 "Looped layers (shared
 * weights)".
 */

import type { BlockSpec, LayerSpec, ModelSpec } from './model';

/**
 * A loop over a contiguous range of weight layers (Inkling-2 `loop_config`: `core_start`, `core_end`,
 * `num_passes`). Layer ids are zero-based indices of the n WEIGHT layers (`num_hidden_layers`), not of applications.
 */
export interface LoopConfig {
  /** First weight layer id of the core (inclusive). Count, 0 ≤ coreStart < coreEnd. */
  coreStart: number;
  /** End of the core (exclusive weight layer id). Count, coreEnd ≤ n. */
  coreEnd: number;
  /** Times the core runs per forward pass, all with the same weights; 1 = no loop. Count, integer ≥ 1. */
  numPasses: number;
}

/** One layer application of a looped model's execution order (one entry of `ModelSpec.layers`). */
export interface LayerApplication {
  /**
   * Weight layer id 0..n−1 whose definition this application runs. Everything per-layer in the config follows it:
   * local (sliding-window) vs global attention, dense vs MoE, quantization module probes.
   */
  layerId: number;
  /** 0-based pass of the core: 0 for layers outside the core and for the core's first pass. Count. */
  pass: number;
  /** Position in the execution order, i.e. the index in `ModelSpec.layers`. Count. */
  index: number;
  /**
   * Execution index of this layer id's FIRST application, whose weights this one re-uses (the original owner, never
   * a chain). Absent for an owner: every layer outside the core and every core layer of pass 0.
   */
  weightsFromLayer?: number;
}

/**
 * Errors of a loop over `numLayers` weight layers (empty = valid): integer bounds with
 * `0 ≤ coreStart < coreEnd ≤ numLayers`, and an integer `numPasses ≥ 1`.
 */
export function validateLoopConfig(numLayers: number, loop: LoopConfig): string[] {
  const errors: string[] = [];
  const { coreStart, coreEnd, numPasses } = loop;
  if (!Number.isInteger(coreStart) || !Number.isInteger(coreEnd)) {
    errors.push(`loop core [${coreStart}, ${coreEnd}) must be integer layer ids`);
  } else if (coreStart < 0 || coreEnd > numLayers || coreStart >= coreEnd) {
    errors.push(
      `loop core [${coreStart}, ${coreEnd}) must be a non-empty range inside [0, ${numLayers})`,
    );
  }
  if (!Number.isInteger(numPasses) || numPasses < 1) {
    errors.push(`loop numPasses ${numPasses} must be an integer ≥ 1`);
  }
  return errors;
}

/**
 * The execution order of `numLayers` weight layers with an optional loop: ids `0..coreStart−1`, then
 * `coreStart..coreEnd−1` repeated `numPasses` times, then `coreEnd..numLayers−1`. Without a loop (or with
 * `numPasses` 1) it is ids `0..numLayers−1` with no `weightsFromLayer`, so a family that builds its layers from it
 * produces the same model as a non-looped build.
 *
 *   applications = coreStart + numPasses·(coreEnd − coreStart) + (numLayers − coreEnd)
 *
 * Inkling-2-Mini (24, {6, 18, 3}): 6 + 3·12 + 6 = 48; pass 1 starts at index 18 (id 6, weights from index 6), pass 2
 * at index 30 (id 6, weights from index 6), the tail at index 42 (id 18). Throws on an invalid loop
 * ({@link validateLoopConfig}).
 */
export function layerApplications(numLayers: number, loop?: LoopConfig): LayerApplication[] {
  if (!Number.isInteger(numLayers) || numLayers < 0) {
    throw new Error(`layerApplications: numLayers ${numLayers} must be an integer ≥ 0`);
  }
  if (loop !== undefined) {
    const errors = validateLoopConfig(numLayers, loop);
    if (errors.length > 0) throw new Error(`layerApplications: ${errors.join('; ')}`);
  }
  const coreStart = loop?.coreStart ?? numLayers;
  const coreEnd = loop?.coreEnd ?? numLayers;
  const numPasses = loop?.numPasses ?? 1;
  const apps: LayerApplication[] = [];
  const push = (layerId: number, pass: number, weightsFromLayer?: number): void => {
    apps.push({
      layerId,
      pass,
      index: apps.length,
      ...(weightsFromLayer !== undefined ? { weightsFromLayer } : {}),
    });
  };
  for (let id = 0; id < coreStart; id++) push(id, 0);
  for (let pass = 0; pass < numPasses; pass++) {
    // Pass 0 of id `id` sits at execution index `id` (the prefix has coreStart entries), so later passes point there.
    for (let id = coreStart; id < coreEnd; id++) push(id, pass, pass === 0 ? undefined : id);
  }
  for (let id = coreEnd; id < numLayers; id++) push(id, 0);
  return apps;
}

/** Display name of an application: `layer.<id>` for pass 0, `layer.<id>.pass<k>` for a later pass k. */
export function applicationName(app: LayerApplication): string {
  return app.pass === 0 ? `layer.${app.layerId}` : `layer.${app.layerId}.pass${app.pass}`;
}

/**
 * `layer` (built for `app.layerId`) as the application `app`: named by {@link applicationName} and, for a repeat,
 * with `weightsFromLayer` set. An owner application keeps its layer's fields as they are (no `weightsFromLayer` key
 * at all), so a non-looped build stays identical.
 */
export function asApplication(layer: LayerSpec, app: LayerApplication): LayerSpec {
  return {
    ...layer,
    name: applicationName(app),
    ...(app.weightsFromLayer !== undefined ? { weightsFromLayer: app.weightsFromLayer } : {}),
  };
}

/** Index of the layer that owns the weights layer `i` runs: its `weightsFromLayer`, else `i` itself. Count. */
export function weightOwner(model: ModelSpec, i: number): number {
  return model.layers[i].weightsFromLayer ?? i;
}

/**
 * Stable key of each block of a layer: `<name>#<n>`, n the 0-based occurrence of that name in the layer (block names
 * are unique in practice, so n is 0). Blocks of one weight group with the same key are the SAME weights.
 */
export function blockKeys(layer: LayerSpec): string[] {
  const seen = new Map<string, number>();
  return layer.blocks.map((b) => {
    const n = seen.get(b.name) ?? 0;
    seen.set(b.name, n + 1);
    return `${b.name}#${n}`;
  });
}

/**
 * The weight groups of the layers in `[start, end)` (default: all layers): owner index → indices of its members that
 * lie in the range, in execution order (an owner's group is the owner and every layer whose `weightsFromLayer` names
 * it). Groups are listed in the order of their first member in the range, so without a loop it is one single-layer
 * group per layer in index order. A group whose owner is before `start` but with repeats in the range is listed too:
 * a pipeline stage holding only repeats stores its own copy (engine/memory.ts).
 */
export function weightGroups(
  model: ModelSpec,
  start = 0,
  end = model.layers.length,
): Map<number, number[]> {
  const groups = new Map<number, number[]>();
  for (let i = start; i < end; i++) {
    const owner = weightOwner(model, i);
    const members = groups.get(owner);
    if (members === undefined) groups.set(owner, [i]);
    else members.push(i);
  }
  return groups;
}

/** One block of a weight group, with the index of the (first) member layer it was taken from. */
export interface GroupBlock {
  /** Index in `ModelSpec.layers` of the member the block was taken from (its placement rule). Count. */
  layerIndex: number;
  /** The block. */
  block: BlockSpec;
}

/**
 * The distinct blocks of a weight group's `members` (layer indices): every block of the first member, then the blocks
 * of later members whose key ({@link blockKeys}) did not appear yet. These are the weights the group stores once.
 * The union, rather than the owner's blocks alone, lets a repeat carry group weights the owner does not execute
 * (Inkling-2's loop gate: shared by the core layer's passes but run only from pass 2 on); `modelSpecErrors` keeps
 * every block with the same key at the same weight shape.
 */
export function weightGroupBlocks(model: ModelSpec, members: readonly number[]): GroupBlock[] {
  const out: GroupBlock[] = [];
  const seen = new Set<string>();
  for (const i of members) {
    const layer = model.layers[i];
    blockKeys(layer).forEach((key, j) => {
      if (seen.has(key)) return;
      seen.add(key);
      out.push({ layerIndex: i, block: layer.blocks[j] });
    });
  }
  return out;
}

/** Number of layers that own their weights (no `weightsFromLayer`): Inkling-2-Mini 24 of 48 applications. Count. */
export function distinctWeightLayers(model: ModelSpec): number {
  return model.layers.filter((l) => l.weightsFromLayer === undefined).length;
}

/**
 * Weight layer id of every entry of `ModelSpec.layers`: the position of its weight owner among the layers that own
 * their weights (no `weightsFromLayer`). {@link layerApplications} lists the owners in checkpoint order (ids
 * `0..n−1`), so this is the checkpoint's layer id `layers.<i>.`; for a model without a loop it is the index itself.
 * Inkling-2-Mini: index 18 (`layer.6.pass1`) → 6, index 42 (`layer.18`) → 18. A layer whose `weightsFromLayer` does
 * not name an owner (an invalid spec, rejected by `modelSpecErrors`) gets −1. Per-layer quantization
 * (`QuantConfig.layerModules`) is keyed by this id. Count.
 */
export function weightLayerIds(model: ModelSpec): number[] {
  // Formula: id(i) = |{ j ≤ owner(i) : layer j owns its weights }| − 1
  const ownerId = new Map<number, number>();
  model.layers.forEach((l, i) => {
    if (l.weightsFromLayer === undefined) ownerId.set(i, ownerId.size);
  });
  return model.layers.map((_, i) => ownerId.get(weightOwner(model, i)) ?? -1);
}

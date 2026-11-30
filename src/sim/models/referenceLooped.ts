/**
 * Hand-written looped reference model (made-up dims) for the shared-weight layer applications of ir/loop.ts. Kept
 * out of `reference.ts` on purpose: the deployment identity pin (engine/identity.test.ts) simulates every export of
 * that module, and its pinned results must not change.
 */

import { decoderLayer, decoderModel } from '../ir/builders';
import { asApplication, layerApplications, type LoopConfig } from '../ir/loop';
import type { ModelSpec } from '../ir/model';

/**
 * Looped tiny model (made-up dims, Inkling-2-Mini-style): 5 weight layers, h 128, GQA without RoPE (4 heads, 2 KV,
 * hd 32, q/k-norm); weight layers 2 and 4 are global (full attention), 0, 1 and 3 local (sliding window 16). Layer 0
 * has a dense ffn of 256, layers 1..4 a MoE (8 experts, top-2, fe 64). `loop` repeats a core of weight layers with
 * shared weights (ir/loop.ts); without it (or with 1 pass) it is the plain 5-layer model. Vocab 1000, untied.
 */
export function tinyLooped(loop?: LoopConfig): ModelSpec {
  return decoderModel({
    name: 'TINY_LOOPED',
    hidden: 128,
    vocab: 1000,
    tieEmbeddings: false,
    source: 'made-up test fixture (looped, Inkling-2-Mini-style)',
    layers: layerApplications(5, loop).map((app) => {
      const id = app.layerId;
      const layer = decoderLayer({
        name: `layer.${id}`,
        hidden: 128,
        mixer: {
          kind: 'gqa',
          heads: 4,
          kvHeads: 2,
          headDim: 32,
          qkNorm: true,
          rope: false,
          ...(id === 2 || id === 4 ? {} : { slidingWindow: 16 }),
        },
        ffn:
          id === 0
            ? { kind: 'dense', intermediate: 256 }
            : { kind: 'moe', experts: 8, topK: 2, expertIntermediate: 64 },
      });
      return asApplication(layer, app);
    }),
  });
}

/** The loop of {@link TINY_LOOPED}: weight layers [1, 3) run 3 times (9 applications: ids 0, 1, 2, 1, 2, 1, 2, 3, 4). */
export const TINY_LOOP: LoopConfig = { coreStart: 1, coreEnd: 3, numPasses: 3 };

/** {@link tinyLooped} with {@link TINY_LOOP}: 9 layer applications over 5 weight layers. */
export const TINY_LOOPED: ModelSpec = tinyLooped(TINY_LOOP);

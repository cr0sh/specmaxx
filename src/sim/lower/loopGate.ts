/**
 * Lowering of a looped model's message gates (block `loop_gate`, Inkling-2-Mini `controllers.*`; see
 * `LoopGateBlock` in ir/model.ts). REPLICATED on every TP rank, like norms and hyper-connections: every rank holds
 * all T tokens' residual vectors and the gate weights are small (Mini: 2.36 M params per core layer). No sequence
 * state. See docs/simulation-model.md §5 "Loop gates".
 *
 * Notation: T = seqs·qLen tokens, h = dim, r = rank, G = gates, C = messageCandidates.
 */

import type { LoopGateBlock } from '../ir/model';
import type { Op } from '../ir/ops';
import { actBpe, elementwise, hpBpe, linearGemm, stepTokens } from './common';
import type { LoweringContext } from './lower';

/**
 * loop_gate ops, in order:
 * 1. `message_read` (only with C > 0): each gate's learned query mixes the C candidates (a `residual_mix`): output
 *    `G·T·h` elements, `6·C` FLOP each, read the C candidate vectors once `C·T·h·bpe(act)` (all gates read the same
 *    ones), write `G·T·h·bpe(act)`, weights the G queries `G·h·bpe(hp)`;
 * 2. `norm`: the weight-free RMSNorms of x (once) and of each message, `(1+G)·T·h` elements read and written;
 * 3. `down`: grouped GEMM, batch G, m T, k 2h, n r (module `residual_mixer`);
 * 4. `forget_gain`: grouped GEMM, batch G, m T, k r, n 2h (the forget and gain projections fused, `outParts [h, h]`);
 * 5. `mix`: `loop_gate_mix` over `G·T·h` outputs, read x, the G messages and the 2G gate pre-activations
 *    `(1+3G)·T·h·bpe(act)`, write `G·T·h·bpe(act)`.
 */
export function lowerLoopGate(block: LoopGateBlock, ctx: LoweringContext): Op[] {
  const T = stepTokens(ctx);
  const h = block.dim;
  const r = block.rank;
  const G = block.gates;
  const C = block.messageCandidates;
  const act = actBpe(ctx);
  const ops: Op[] = [];
  if (C > 0) {
    // Formula: message_read: elems = G·T·h, flopsPerElem = 6·C; read C·T·h·bpe(act); write G·T·h·bpe(act);
    //          weights G·h·bpe(hp)
    // See docs/simulation-model.md §5 "Loop gates"
    ops.push(
      elementwise(
        `${block.name}.message_read`,
        'residual_mix',
        {
          elems: G * T * h,
          flopsPerElem: 6 * C,
          activationReadBytes: C * T * h * act,
          activationWriteBytes: G * T * h * act,
          weightBytes: G * h * hpBpe(ctx),
        },
        ctx,
      ),
    );
  }
  // Formula: norm: elems = (1+G)·T·h; read = write = (1+G)·T·h·bpe(act); no weights
  const normElems = (1 + G) * T * h;
  ops.push(
    elementwise(
      `${block.name}.norm`,
      'rmsnorm',
      {
        elems: normElems,
        activationReadBytes: normElems * act,
        activationWriteBytes: normElems * act,
      },
      ctx,
    ),
  );
  // Formula: down: batch G, m = T, n = r, k = 2h;  forget_gain: batch G, m = T, n = 2h, k = r (module residual_mixer)
  ops.push(
    linearGemm(`${block.name}.down`, { m: T, n: r, k: 2 * h }, ctx, {
      batch: G,
      module: 'residual_mixer',
    }),
    linearGemm(`${block.name}.forget_gain`, { m: T, n: 2 * h, k: r }, ctx, {
      batch: G,
      module: 'residual_mixer',
      outParts: [h, h],
    }),
  );
  // Formula: mix: elems = G·T·h; read (1+3G)·T·h·bpe(act); write G·T·h·bpe(act)
  const outElems = G * T * h;
  ops.push(
    elementwise(
      `${block.name}.mix`,
      'loop_gate_mix',
      {
        elems: outElems,
        activationReadBytes: (1 + 3 * G) * T * h * act,
        activationWriteBytes: outElems * act,
      },
      ctx,
    ),
  );
  return ops;
}

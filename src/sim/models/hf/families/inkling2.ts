/**
 * Inkling-2 config → logical IR (transformers `models/inkling2/modular_inkling2.py` and
 * `models/inkling2_loop/modular_inkling2_loop.py`; repos thinkingmachines/Inkling-2-small (`inkling2`,
 * `Inkling2ForConditionalGeneration`) and thinkingmachines/Inkling-2-Mini (`inkling2_loop`,
 * `Inkling2LoopForConditionalGeneration`)). Both share this one builder; the loop variant adds
 * `text_config.loop_config`. Inkling gen 1 is `inkling.ts`.
 *
 * Per weight layer id i (never hard-coded; everything comes from the config):
 * - attention: local (sliding window `sliding_window_size`, `swa_*` heads / dims) if i ∈ `local_layer_ids`, else
 *   global (full attention, `num_attention_heads`, relative bias over `rel_extent`); no RoPE (`rope: false`), q/k
 *   normalization, a sigmoid output gate (`attn.gate_attn` → `outputGate`), input-dependent relative bias (`wr_du`,
 *   `rel_logits_proj` → `relativeBias { d_rel, extent }`), K and V short convs of `sconv_kernel_size` taps
 *   (`kvConvKernel`; global layers' convs are dynamic, see notes);
 * - post-attention and post-MLP short convs (`attn_sconv`, `mlp_sconv` → `shortConv`);
 * - MoE of `n_routed_experts`, top `num_experts_per_tok`, each `intermediate_size` wide, `n_shared_experts` (0 in
 *   both repos), activation `softcap(gate)·sigmoid(gate)·softcap(up)` = the IR's `situ` (Kimi K3's tanh-bounded SiLU);
 * - Attention Residuals with blocks of `n_layers_per_attn_res_block` layers, by LAYER ID (each loop pass restarts
 *   from the prelude's block states, `modular_inkling2_loop.py`), and the final output mix (`attnResCollapse`);
 * - untied embedding / unembedding.
 * Loop (`loop_config {core_start, core_end, num_passes, gate_rank, is_varloop}`): the layer applications of
 * ir/loop.ts (Mini: 24 weight layers, core [6, 18) × 3 → 48 applications); passes ≥ 2 of a core layer add its loop
 * gates (`controllers.{attn,k,v,mlp}` → a 3-gate `mixer_loop_gate` and a 1-gate `ffn_loop_gate`, rank `gate_rank`),
 * each with a message read over C candidates, C = the attention-residual block boundaries inside the core (the
 * previous pass's middle block summaries plus its final hidden state; Mini: 2).
 * Excluded: the vision tower (estimated exactly from `vision_config`, for the param check) and the MTP block drafter
 * (`mtp_config`, in `mtp.safetensors`, which the Hub total leaves out). See docs/hf-loader.md §3, §7 and
 * docs/simulation-model.md §5 "Loop gates", §9.
 */
import { attnResCollapse, decoderLayer, decoderModel } from '../../../ir/builders';
import type { DecoderLayerParams, MixerParams } from '../../../ir/builders';
import { asApplication, layerApplications, type LoopConfig } from '../../../ir/loop';
import { modelSpecErrors } from '../../../ir/validateModel';
import { createReader, type ConfigReader } from '../reader';
import type { FamilyEntry } from '../types';

/**
 * Parameters of the Inkling-2 vision tower from `vision_config`, exact for both repos (318,256,128 Mini, 327,693,312
 * Small = the `model.visual.*` tensors of the safetensors headers). A CLIP-style ViT of `num_hidden_layers` layers at
 * width d with an MLP of `mlp_ratio·d` (all with biases, two LayerNorms and two layer-scale vectors per layer), a
 * `native_patch_size² · 3 → d` patch embedding, a `posemb_grid_size²` position table, class token and its position,
 * the pre-LayerNorm, then the adapter `proj_in: d·m² → projection_hidden_dim` (m = `adapter_merge_size`) and
 * `proj_out: projection_hidden_dim → text hidden`. Unit: params. Feeds only the param check.
 */
export function inkling2VisionParams(v: ConfigReader, textHidden: number): number {
  const d = v.int('hidden_size');
  const layers = v.int('num_hidden_layers');
  const ffn = Math.round(v.num('mlp_ratio') * d);
  const patch = v.int('native_patch_size');
  const grid = v.int('posemb_grid_size');
  const merge = v.int('adapter_merge_size');
  const proj = v.int('projection_hidden_dim');
  // Formula: P_layer = 4·d² + 4·d (q, k, v, o + biases) + 2·d·ffn + ffn + d (MLP + biases) + 6·d (2 LN, 2 layer scales)
  const perLayer = 4 * d * d + 4 * d + 2 * d * ffn + ffn + d + 6 * d;
  // Formula: P_embed = patch²·3·d + grid²·d + 2·d (class token, its position) + 2·d (pre-LN)
  const embed = patch * patch * 3 * d + grid * grid * d + 4 * d;
  // Formula: P_adapter = (d·m²)·proj + proj·h_text
  const adapter = d * merge * merge * proj + proj * textHidden;
  return layers * perLayer + embed + adapter;
}

/**
 * Message candidates of each loop gate's message read: the attention-residual block boundaries (ids i with
 * `i % B == 0`) inside the core `[coreStart, coreEnd)`. The previous pass's block summaries after its first one plus
 * its final hidden state (`modular_inkling2_loop.py`: `block_states[..., num_pre_loop_blocks + 1:]` and
 * `previous_hidden_states`). At least 1. Count.
 */
function messageCandidates(loop: LoopConfig, blockSize: number): number {
  let boundaries = 0;
  for (let i = loop.coreStart; i < loop.coreEnd; i++) if (i % blockSize === 0) boundaries++;
  // Formula: C = |{ i ∈ [coreStart, coreEnd) : i mod B = 0 }| (= (boundaries − 1) summaries + 1 hidden state)
  return Math.max(1, boundaries);
}

/** Family entry for the Inkling-2 language decoder (with or without a loop), excluding vision and MTP. */
export const inkling2Family: FamilyEntry = {
  family: 'inkling2',
  modelTypes: ['inkling2', 'inkling2_loop', 'inkling2_text', 'inkling2_loop_text'],
  architectures: ['Inkling2ForConditionalGeneration', 'Inkling2LoopForConditionalGeneration'],
  build(text, top, files) {
    const r = createReader(text, top === text ? '' : 'text_config');
    const t = createReader(top, '', r.errors);
    const hidden = r.int('hidden_size');
    const vocab = r.int('vocab_size');
    const n = r.int('num_hidden_layers');
    if (n === 0 || hidden === 0 || vocab === 0)
      r.errors.push('text_config: hidden_size, vocab_size and num_hidden_layers must be positive');
    const local = r.numArray('local_layer_ids');
    const heads = r.int('num_attention_heads');
    const kvHeads = r.int('num_key_value_heads');
    const headDim = r.int('head_dim');
    const swaHeads = r.int('swa_num_attention_heads');
    const swaKvHeads = r.int('swa_num_key_value_heads');
    const swaHeadDim = r.int('swa_head_dim');
    const window = r.int('sliding_window_size');
    const extent = r.int('rel_extent');
    const relDim = r.int('d_rel');
    const conv = r.int('sconv_kernel_size');
    const qBias = r.bool('q_bias', false);
    const outBias = r.bool('o_bias', false);
    const blockSize = r.int('n_layers_per_attn_res_block');
    const experts = r.int('n_routed_experts');
    const topK = r.int('num_experts_per_tok');
    const expertWidth = r.int('intermediate_size');
    const shared = r.optInt('n_shared_experts') ?? 0;
    const loopCfg = r.optObj('loop_config');
    if (local.some((i) => !Number.isInteger(i) || i < 0 || i >= n))
      r.errors.push('text_config.local_layer_ids: expected zero-indexed decoder layer IDs');
    if (blockSize < 1) r.errors.push('text_config.n_layers_per_attn_res_block: must be ≥ 1');
    let loop: LoopConfig | undefined;
    let gateRank = 0;
    let varLoop = false;
    if (loopCfg !== undefined) {
      loop = {
        coreStart: loopCfg.int('core_start'),
        coreEnd: loopCfg.int('core_end'),
        numPasses: loopCfg.int('num_passes'),
      };
      gateRank = loopCfg.int('gate_rank');
      varLoop = loopCfg.bool('is_varloop', false);
      if (loop.coreStart >= loop.coreEnd || loop.coreEnd > n || loop.numPasses < 1) {
        r.errors.push(
          `text_config.loop_config: core [${loop.coreStart}, ${loop.coreEnd}) must lie inside [0, ${n}) and num_passes must be ≥ 1`,
        );
      }
      if (gateRank < 1) r.errors.push('text_config.loop_config.gate_rank: must be ≥ 1');
    }
    const v = t.optObj('vision_config');
    const vision = v === undefined ? 0 : inkling2VisionParams(v, hidden);
    const mtp = t.optObj('mtp_config');
    if (r.errors.length) return { kind: 'invalid_config', errors: r.errors };

    const mixer = (isLocal: boolean): MixerParams => ({
      kind: 'gqa',
      heads: isLocal ? swaHeads : heads,
      kvHeads: isLocal ? swaKvHeads : kvHeads,
      headDim: isLocal ? swaHeadDim : headDim,
      qkNorm: true,
      rope: false,
      qkvBias: qBias,
      outBias,
      outputGate: true,
      relativeBias: { relDim, extentTokens: isLocal ? window : extent },
      ...(isLocal ? { slidingWindow: window } : {}),
      kvConvKernel: conv,
    });
    const gate: DecoderLayerParams['loopGate'] =
      loop === undefined
        ? undefined
        : {
            rank: gateRank,
            mixerGates: 3,
            ffnGates: 1,
            messageCandidates: messageCandidates(loop, blockSize),
          };
    // Each application is built from its weight layer id; repeats (pass ≥ 1) also run the core layer's loop gates.
    const layers = layerApplications(n, loop).map((app) =>
      asApplication(
        decoderLayer({
          hidden,
          mixer: mixer(local.includes(app.layerId)),
          shortConv: { kernel: conv },
          residual: { kind: 'attn_res', blockSize, layerIndex: app.layerId },
          ffn: {
            kind: 'moe',
            experts,
            topK,
            expertIntermediate: expertWidth,
            sharedExperts: shared,
            sharedIntermediate: shared > 0 ? expertWidth : 0,
            activation: 'situ',
          },
          ...(app.pass > 0 && gate !== undefined ? { loopGate: gate } : {}),
        }),
        app,
      ),
    );
    const model = decoderModel({
      name: files.id,
      hidden,
      vocab,
      tieEmbeddings: false,
      layers,
      beforeHead: [attnResCollapse({ blockSize, layers: n, dim: hidden })],
      source: files.id,
    });
    const errors = modelSpecErrors(model);
    if (errors.length) return { kind: 'invalid_config', errors };
    return {
      kind: 'ok',
      model,
      // The MTP drafter lives in mtp.safetensors, which the Hub's safetensors total leaves out: no estimate.
      mtpParamsEstimate: 0,
      visionParamsEstimate: vision,
      excludedParts: [...(mtp ? ['MTP'] : []), ...(v ? ['vision tower'] : [])],
      notes: [
        'Language decoder only: the vision tower is excluded (its parameters are counted from vision_config for the param check).',
        ...(mtp
          ? [
              'MTP (mtp_config) is a DSpark-style block drafter in mtp.safetensors; not modelled and not used for speculative decoding.',
            ]
          : []),
        ...(loop
          ? [
              `Loop: layers ${loop.coreStart}–${loop.coreEnd - 1} run ${loop.numPasses}× with shared weights; each pass keeps its own KV and conv state and re-reads the weights.`,
            ]
          : []),
        ...(varLoop
          ? ['loop_config.is_varloop: modelled with the fixed num_passes (no early exit).']
          : []),
        'Approximated: global layers’ dynamic K/V convs as static ones; one attention-residual mix per sublayer (global layers mix q, k and v inputs separately).',
        'Negligible and not modelled: attention sinks, value norm, log-scaled q/rel states, l2 clips, the logit softcap, router bias, embedding norm.',
      ],
    };
  },
};

/**
 * Thinking Machines Inkling-2 exports: `hf_quant_config.json` with `quant_method: "inkling2"`
 * (thinkingmachines/Inkling-2-Mini and Inkling-2-small, both read at their HF `main`). Schema:
 *
 *   { "quant_method": "inkling2",
 *     "model": { "parameter_groups": [ { compute_dtype, output_dtype, weight_transform, weight_block_shape,
 *                                        required_activation_quantization: null | { format, block_size, ... },
 *                                        tensors: [ <full tensor name>, ... ] }, ... ] },
 *     "mtp": { "parameter_groups": [...] } }
 *
 * Every tensor of the checkpoint is listed in exactly one group, by its full name (`model.llm.layers.3.attn.wq_du.weight`,
 * fused experts without the suffix: `model.llm.layers.3.mlp.experts.w13_weight`). The groups of both repos:
 * float32 (attention-residual and cross-pass queries, router bias), bfloat16 (embedding, every attention projection,
 * router weight, loop gates, norms, vision tower), nvfp4 W4A4 (experts of the first layers: Mini 0–19, Small 0–39),
 * mxfp8 W8A8 (experts of the last layers: Mini 20–23, Small 40–47), and the unembedding (bfloat16). No KV-cache
 * quantization. The config.json `quantization_config {quant_method: "modelopt", quant_algo: "NVFP4"}` of the same
 * repos is a terse label that would make every linear NVFP4, so this file takes precedence (`quant/index.ts`; SGLang
 * does the same: `if quant_config_dict.get("quant_method") == "inkling2": return quant_config_dict`).
 *
 * Group → format ({@link inkling2GroupFormat}): `float32` / `bfloat16` / `float16` casts are unquantized in that
 * dtype; `nvfp4`, `mxfp8`, `mxfp4` store weights in that format (block scales inside the dtype), with the GEMM input
 * quantized to the format of `required_activation_quantization.format` (`nvfp4_e2m1` → nvfp4, `mxfp8_e4m3` → mxfp8,
 * `mxfp4_*` → mxfp4), or weight-only when it is null. The per-tensor fp32 amax / scale denominators are ≈ 0 bits.
 * A probe (`moduleClass.ts`) takes the group of its tensor (`<probe>` or `<probe>.weight`); probes that name no listed
 * tensor stay in the model dtype. The expert precision differs between layers, so the reading asks `assemble.ts` for
 * per-layer formats (`perLayer`), which end up in `QuantConfig.layerModules`. See docs/simulation-model.md §2, §5
 * "Module formats" and docs/hf-loader.md §4.
 */

import type { Dtype } from '../../../ir/dtype';
import type { ModuleQuant } from '../../../ir/model';
import type { SchemeContext, SchemeReading } from './common';
import { describeFormat, moduleFormat, objAt, strAt, strListAt } from './common';
import { isJsonObject } from '../reader';

/** True when a parsed `hf_quant_config.json` is the Inkling-2 parameter-group schema (`quant_method: "inkling2"`). */
export function isInkling2QuantConfig(hfQuantConfig: unknown): boolean {
  return strAt(hfQuantConfig, 'quant_method')?.toLowerCase() === 'inkling2';
}

/** Storage dtype of a cast `compute_dtype` (`float32`, `bfloat16`, `float16`), or undefined. */
function castDtype(name: string): Dtype | undefined {
  switch (name) {
    case 'float32':
      return 'fp32';
    case 'bfloat16':
      return 'bf16';
    case 'float16':
      return 'fp16';
    default:
      return undefined;
  }
}

/** GEMM-input dtype of a `required_activation_quantization.format` (`nvfp4_e2m1`, `mxfp8_e4m3`, `mxfp4_*`), or undefined. */
function activationDtype(format: string | undefined): Dtype | undefined {
  if (format === undefined) return undefined;
  const f = format.toLowerCase();
  if (f.startsWith('nvfp4')) return 'nvfp4';
  if (f.startsWith('mxfp8')) return 'mxfp8';
  if (f.startsWith('mxfp4')) return 'mxfp4';
  return undefined;
}

/**
 * Format of one parameter group, or null when its `compute_dtype` is unknown. Casts are unquantized in their dtype;
 * `nvfp4` / `mxfp8` / `mxfp4` weights are W4A4 / W8A8 when `required_activation_quantization.format` names the same
 * family, else weight-only.
 */
export function inkling2GroupFormat(group: unknown): ModuleQuant | null {
  const compute = (strAt(group, 'compute_dtype') ?? '').toLowerCase();
  const cast = castDtype(compute);
  if (cast !== undefined) return moduleFormat(cast);
  const act = activationDtype(strAt(objAt(group, 'required_activation_quantization'), 'format'));
  switch (compute) {
    case 'nvfp4':
    case 'mxfp8':
    case 'mxfp4':
      return moduleFormat(compute, 0, act);
    default:
      return null;
  }
}

/** Read an Inkling-2 `hf_quant_config.json` (the whole parsed file). */
export function readInkling2(hfQuantConfig: unknown, ctx: SchemeContext): SchemeReading {
  const notes: string[] = [];
  const groups = objAt(hfQuantConfig, 'model')?.parameter_groups;
  const byTensor = new Map<string, ModuleQuant>();
  const formats = new Set<string>();
  if (Array.isArray(groups)) {
    groups.forEach((g, i) => {
      if (!isJsonObject(g)) return;
      const format = inkling2GroupFormat(g);
      if (format === null) {
        notes.push(
          `inkling2 parameter group ${i}: unknown compute_dtype '${strAt(g, 'compute_dtype') ?? '?'}'; kept ${ctx.modelDtype}`,
        );
        return;
      }
      for (const t of strListAt(g, 'tensors')) byTensor.set(t, format);
      formats.add(describeFormat(format));
    });
  } else {
    notes.push(`inkling2 hf_quant_config without model.parameter_groups; kept ${ctx.modelDtype}`);
  }
  // Formula: format(probe) = group of the tensor `<probe>` or `<probe>.weight`, else the model dtype
  const resolve = (p: { name: string }): ModuleQuant =>
    byTensor.get(p.name) ?? byTensor.get(`${p.name}.weight`) ?? ctx.native;
  return {
    label: `inkling2 parameter groups (${[...formats].join('; ')})`,
    source: 'hf_quant_config.json',
    resolve,
    ignoreLists: [],
    notes,
    perLayer: true,
  };
}

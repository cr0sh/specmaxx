/**
 * The model quick-select list of the model picker (the user's shortlist) and the default model. Any other
 * Hugging Face repo id can still be typed or pasted.
 */

/** Hugging Face repo id of the default model; its config is bundled (`bundledModel.ts`) for an offline first paint. */
export const DEFAULT_MODEL_ID = 'Qwen/Qwen3.8-27B';

/** One shortlist entry. */
export interface ShortlistModel {
  /** Hugging Face repo id `owner/name`. */
  id: string;
  /** Display name. */
  name: string;
}

/**
 * The user's shortlist, in their order. Repo ids are the ones the loader's fixtures were taken from
 * (`src/sim/models/__fixtures__/`).
 */
export const MODEL_SHORTLIST: ShortlistModel[] = [
  { id: 'Qwen/Qwen3.8-Flash-Next', name: 'Qwen3.8-Flash-Next' },
  { id: 'Qwen/Qwen3.8-27B', name: 'Qwen3.8-27B' },
  { id: 'deepseek-ai/DeepSeek-V4.1-Flash', name: 'DeepSeek-V4.1-Flash' },
  { id: 'deepseek-ai/DeepSeek-V4-Flash-0731', name: 'DeepSeek-V4-Flash-0731' },
  { id: 'moonshotai/Kimi-K3', name: 'Kimi K3' },
  { id: 'moonshotai/Kimi-K3.1-Pro', name: 'Kimi K3.1-Pro' },
  { id: 'zai-org/GLM-5.3-Flash', name: 'GLM-5.3 Flash' },
  { id: 'zai-org/GLM-5.3', name: 'GLM-5.3' },
  { id: 'mistralai/Mistral-Large-4-1T-A52B', name: 'Mistral Large 4' },
  // Gated: without a token, its config and metadata come from the ungated mirror in `src/hf/mirrors.ts` (the
  // fixture is stored under the mirror's id).
  { id: 'meta-models/Muse-Spark-Open-816B-A42B', name: 'Muse Spark' },
  { id: 'thinkingmachines/Inkling-2-Mini', name: 'Inkling 2 Mini' },
  { id: 'thinkingmachines/Inkling-2-small', name: 'Inkling 2 Small' },
  { id: 'MiniMaxAI/MiniMax-M3', name: 'Minimax M3' },
  { id: 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16', name: 'Nemotron 3.5 Lightning' },
  { id: 'nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4', name: 'Nemotron 3.5 Super VL' },
];

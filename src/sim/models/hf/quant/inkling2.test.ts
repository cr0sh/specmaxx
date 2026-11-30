// Inkling-2 `hf_quant_config.json` (`quant_method: "inkling2"` parameter groups): fixtures are the repos' files at
// HF main (thinkingmachines/Inkling-2-Mini sha c9d0283, Inkling-2-small); see src/sim/models/__fixtures__/README.md.

import { describe, expect, it } from 'vitest';
import { fixtureRepoFiles } from '../../__fixtures__/fixtures.testutil';
import { isJsonObject } from '../reader';
import { deriveQuantDefaults } from './index';
import { inkling2GroupFormat, isInkling2QuantConfig } from './inkling2';

function derive(id: string, withHfQuant = true) {
  const files = fixtureRepoFiles(id);
  if (!isJsonObject(files.config) || !isJsonObject(files.config.text_config))
    throw new Error('fixture shape');
  return deriveQuantDefaults({
    top: files.config,
    text: files.config.text_config,
    ...(withHfQuant ? { hfQuantConfig: files.hfQuantConfig } : {}),
  });
}

const NVFP4_W4A4 = { weights: { dtype: 'nvfp4' }, gemmInput: 'nvfp4' };
const MXFP8_W8A8 = { weights: { dtype: 'mxfp8' }, gemmInput: 'mxfp8' };

describe('Inkling-2 parameter groups', () => {
  it('group formats: casts unquantized, nvfp4 / mxfp8 with their activation quantization', () => {
    expect(inkling2GroupFormat({ compute_dtype: 'float32' })).toEqual({
      weights: { dtype: 'fp32' },
    });
    expect(inkling2GroupFormat({ compute_dtype: 'bfloat16' })).toEqual({
      weights: { dtype: 'bf16' },
    });
    expect(
      inkling2GroupFormat({
        compute_dtype: 'nvfp4',
        required_activation_quantization: { format: 'nvfp4_e2m1', block_size: 16 },
      }),
    ).toEqual(NVFP4_W4A4);
    expect(
      inkling2GroupFormat({
        compute_dtype: 'mxfp8',
        required_activation_quantization: { format: 'mxfp8_e4m3', block_size: 32 },
      }),
    ).toEqual(MXFP8_W8A8);
    expect(
      inkling2GroupFormat({ compute_dtype: 'nvfp4', required_activation_quantization: null }),
    ).toEqual({ weights: { dtype: 'nvfp4' } });
    expect(inkling2GroupFormat({ compute_dtype: 'int3' })).toBeNull();
    expect(isInkling2QuantConfig({ quant_method: 'inkling2' })).toBe(true);
    expect(isInkling2QuantConfig({ quantization: { quant_algo: 'NVFP4' } })).toBe(false);
  });

  it.each([
    ['thinkingmachines/Inkling-2-Mini', 20, 24],
    ['thinkingmachines/Inkling-2-small', 40, 48],
  ])(
    '%s: attention bf16, experts nvfp4 W4A4 with layers %i.. mxfp8 W8A8 per layer, bf16 KV',
    (id, firstMx, n) => {
      const d = derive(id);
      expect(d.source).toBe('hf_quant_config.json');
      expect(d.quant).toEqual({
        weights: { dtype: 'nvfp4' },
        activations: 'bf16',
        kvCache: { dtype: 'bf16' },
        // Attention (incl. the output gate) stays bf16, not nvfp4 as the config.json label would make it.
        modules: { attention: { weights: { dtype: 'bf16' } }, routed_experts: NVFP4_W4A4 },
        layerModules: [
          { layers: { from: firstMx, to: n }, modules: { routed_experts: MXFP8_W8A8 } },
        ],
      });
      // Embedding, unembedding and the loop gates (residual_mixer) are bf16 = their defaults: no fields.
      expect(d.explicit).toEqual(['modules', 'layerModules']);
      expect(d.notes.join('\n')).toContain(`layers ${firstMx}–${n - 1} are mxfp8`);
      expect(d.notes.join('\n')).not.toMatch(/no known module|unrecognised/);
    },
  );

  it('takes precedence over the config.json {modelopt, NVFP4} label; without it that label applies to every linear', () => {
    const without = derive('thinkingmachines/Inkling-2-Mini', false);
    expect(without.source).toBe('quantization_config');
    expect(without.quant.modules?.attention).toEqual(NVFP4_W4A4); // every linear but the LM head
    expect(without.quant.weights.dtype).toBe('nvfp4');
    expect(without.quant.layerModules).toBeUndefined();
  });
});

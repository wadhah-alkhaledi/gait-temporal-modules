"""128-step variant (Table 7).

The same runs as compare_encoders.py with the two max-pooling layers of the front-end removed, so the
temporal module receives all 128 time steps of each sample instead of 32. The Transformer's sinusoidal
positional encoding is extended to 128 positions with the same formula (no parameters added). All other
settings are those of compare_encoders.py.

Example:
  python experiments/sequence_length.py --arch cnn_bimamba --seed 0 --dataset ouisir --sampler pk \
      --data data/OU-ISIR --out runs/ouisir_128steps_cnn_bimamba_seed0.json
"""
import compare_encoders

if __name__ == "__main__":
    compare_encoders.main(pooling_default=False)

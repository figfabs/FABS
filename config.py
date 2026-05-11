# FABS: Firefly-Aware BNS with Data-Sensitivity
# All hyperparameters in one place

# Network
DIM_HIDDEN = 32
GROW_RATIO = 0.05           # fraction of neurons to split (gentle growth)
GRANULARITY = 3
MAX_PARAMS = 300_000        # hard param budget — revert split if exceeded

# Controller
MAX_TASKS = 5
ACTION_EMBED_DIM = 16
LSTM_HIDDEN = 64
CONTROLLER_LR = 1e-3
ENTROPY_COEFF = 1e-2        # encourage exploration with small iteration budget
BETA = 2.0                  # strong growth penalty in reward
GAMMA = 0.1                 # current-task accuracy improvement weight

# Zero-cost-proxy controller (experimental)
CONTROLLER_TYPE = 'rl'      # 'rl' | 'proxy' | 'width_nas'
PROXY_NAME = 'synflow'      # 'synflow' | 'nwot' | 'combined'
PROXY_TEMPERATURE = 0.5     # 0 = argmax sample, >0 = softmax sample
PROXY_SCORE_BATCH = 16
PROXY_VERBOSE = False        # print per-(layer, action) score table

# Width-NAS controller (option B: lock-at-task-0)
WIDTH_NAS_N_CANDIDATES = 64
WIDTH_NAS_TOP_K = 1
WIDTH_NAS_PROXY = 'snip'    # 'snip' | 'plain' | 'params' | ...
WIDTH_NAS_LOCK_AT_TASK0 = True
WIDTH_NAS_CHOICES = (4, 8, 16, 24, 32)  # 64 was tested 2026-04-28: snip picked [64,32,16] @25k params, +7.2pt CI but +1.5min wall; reverted
WIDTH_NAS_N_LAYERS = 3      # match sp_small_cnn (3 splittable layers + head)
WIDTH_NAS_VERBOSE = True

# Training
N_ITERS_PER_TASK = 15
EPOCHS_PER_ITER = 3
BATCH_SIZE = 64
LR = 0.01
L2_TRANSFER_ETA = 0.01

# Data sensor
ADAPT_EPSILON = 0.10        # accuracy drop threshold (was 0.05; tightened to cut spffn triggers)
N_BATCHES_SPLIT = 2         # batches for Firefly scoring (was 5; 60% forward-pass cut)

# Replay
VAL_SAMPLES_PER_TASK = 200
REPLAY_SIZE = 500            # per-task replay buffer (images); was hardcoded 50
DERPP_ALPHA = 0.0            # DER++ MSE distill weight on stored soft logits.
                             # 0 = off (master behaviour). Buzzega 2020 uses ~0.5.
DERPP_BETA = 1.0             # DER++ CE weight on hard labels of replay batch.
                             # FABS master uses 1.0 (task-slice CE). Buzzega
                             # 2020 reports best with beta=0.5 for SCIFAR10.

# Dataset
N_TASKS = 5
N_CLASSES_PER_TASK = 2
DATA_SEED = 42

# ASL Sign Recognition model

## Summary

This project recognizes isolated American Sign Language signs from video. MediaPipe extracts hand and face landmarks from each frame, and a causal attention model classifies the clip as one of 250 signs.

- **Approach:** separate streams for the dominant hand, non-dominant hand and face, combined with alternating temporal and cross-part attention
- **Data:** PopSign ASL v1.0, with 47 Deaf signers and 250 signs
- **Result:** 93.9% validation accuracy on 8 signers never seen in training
- **Built for live use:** the network is causal, so it can update its prediction as a sign unfolds

## Model Architecture

The model classifies isolated ASL signs (250 classes) from MediaPipe landmarks. It treats each clip as three parallel streams (dominant hand, non-dominant hand and face) and alternates attention **over time** within each stream with attention **across streams** at each time step. The network is fully causal, so it can update its prediction as a sign unfolds.

```mermaid
flowchart TD
    A["Dominant hand<br/>(B, L, 72)"] --> A1["Causal CNN embedder"]
    B["Non-dominant hand<br/>(B, L, 72)"] --> B1["Causal CNN embedder"]
    C["Face<br/>(B, L, 184)"] --> C1["Causal CNN embedder"]
    A1 --> D["Stack + part embedding<br/>(B, 3, T, 192), T = L/2"]
    B1 --> D
    C1 --> D
    D --> E
    subgraph BLOCK["Factorized block × N"]
        E["Temporal self-attention<br/>within each part, causal, RoPE"] --> F["Cross-part attention<br/>across parts, same time step"]
        F --> G["Feed-forward network"]
    end
    G --> H["Causal running mean per part<br/>concatenate → (B, T, 576)"]
    H --> I["Linear → (B, T, 250)"]
```

`B` = batch size, `L` = frames (up to 128), `T` = time steps after pooling (up to 64).

### Input streams

| Stream | Features per frame | Contents |
|---|---|---|
| Dominant hand | 72 | Hand shape (40), location relative to face and shoulders (16), velocity (16) |
| Non-dominant hand | 72 | Same as above |
| Face | 184 | Lips, eyes and eyebrows in face-local coordinates |

Clips are mirrored during preprocessing so the dominant hand always lands in the same stream. A per-part mask records the frames where a hand or face was not detected.

### Part embedders

Each stream has its own embedder with separate weights: three causal `Conv1d` layers (kernel size 5), each followed by LayerNorm and LeakyReLU. A `MaxPool(2)` then halves the time length. The three outputs are stacked into a grid of tokens, and a learned part embedding identifies the stream each token came from.

### Factorized attention blocks

Each block applies three pre-LayerNorm residual sub-layers:

1. **Temporal self-attention:** each part attends to its own current and past time steps, capturing how it has moved. Rotary position embeddings (RoPE) encode relative time.
2. **Cross-part attention:** at each time step, the hands and face attend to each other, capturing how they relate at that moment.
3. **Feed-forward network:** a 2× expansion applied to each token.

After one full block, information from every part at every earlier time step can reach any token. Undetected parts are masked out as attention keys, so they never influence other tokens.

### Readout

A masked running mean summarizes each part up to the current time step. The three summaries are concatenated and passed through a linear layer, giving class logits at every step.

## Dataset

The preprocessed dataset used for training is at https://www.kaggle.com/datasets/tait3r/popsign-asl-landmarks

The model is trained on [PopSign ASL v1.0](https://signdata.cc.gatech.edu/), a Georgia Tech dataset of isolated ASL signs recorded on Pixel 4A selfie cameras and released under CC BY 4.0. This project uses its "game" videos, which show the intended sign. The "non-game" videos are excluded because their labels are noisy.

| Property | Value |
|---|---|
| Signs | 250 |
| Signers | 47 Deaf signers |
| "Game" videos | 165,198 |
| Video format | Portrait, 1944×2592, ~30 fps |

### Signer split

The project uses PopSign's own split. No signer appears in more than one set, so accuracy measures how well the model generalizes to new people.

| Split | Signers |
|---|---|
| Train | 31 |
| Validation | 8 |
| Test | 8 |

### Landmark extraction

The full set of videos is about 1 TB, so each one is streamed, processed with MediaPipe Holistic (0.10.21) and then deleted. Only the x and y coordinates of 144 selected landmarks are stored:

| Group | Landmarks |
|---|---|
| Hands | 42 (21 per hand) |
| Lips | 40 |
| Eyes | 32 |
| Eyebrows | 20 |
| Pose (nose, shoulders, elbows, wrists) | 7 |
| Face anchors | 3 |

MediaPipe's depth (z) values are dropped because they are much less reliable than x and y.

### Preprocessing

1. **Mirroring:** clips are flipped where needed so the dominant hand is always in the same slot.
2. **Filtering and trimming:** clips with fewer than 5 complete hand frames are removed, and frames before the first and after the last detected hand are cut.
3. **Length limit:** clips longer than 128 frames are subsampled at a fixed stride.
4. **Normalization:** hand shape is measured relative to the wrist and hand size, and hand location relative to the nose and shoulders, scaled by face width. Features are then standardized using training-set statistics only.
5. **Missing detections:** undetected hands or faces are set to zero and masked.

### Augmentation

Training clips are randomly varied in speed, rotation, shear and horizontal stretch. Random blocks of time and regions of the frame are also masked out.

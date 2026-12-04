# CNN fundamentals

The [basic CNN notebook](../notebooks/02_basic_CNN.ipynb) loads 256 × 256 RGB images through the [shared loader](../src/data.py). Each pixel has one red, green and blue sample stored as an unsigned 8-bit integer. The model’s rescaling layer divides values by 255, so an RGB triple of (255, 128, 0) becomes approximately (1, 0.502, 0). ImageNet backbone experiments use the preprocessing expected by each backbone.

## Layers and parameters

A convolution slides a learned kernel across the image. A kernel produces one feature map by taking the sum of elementwise products over its spatial window and all input channels, then adding a bias at each location. Keras `Conv2D` uses cross-correlation, which applies kernel weights in their stored order. The same weights are reused at every spatial location.

| Layer | Output per image | Trainable parameters |
| --- | --- | ---: |
| RGB input and rescaling | 256 × 256 × 3 | 0 |
| 32 filters, 5 × 5, valid padding, stride 1, ReLU | 252 × 252 × 32 | (5 × 5 × 3 + 1) × 32 = 2,432 |
| 2 × 2 max pooling, stride 2 | 126 × 126 × 32 | 0 |
| 64 filters, 5 × 5, valid padding, stride 1, ReLU | 122 × 122 × 64 | (5 × 5 × 32 + 1) × 64 = 51,264 |
| Global max pooling | 64 | 0 |
| One sigmoid unit | 1 | 64 + 1 = 65 |
| **Total** | | **53,761** |

The first convolution’s full kernel tensor has shape 5 × 5 × 3 × 32. Under valid padding and stride 1, the spatial output is input size minus kernel size plus one. ReLU applies max(0, x) elementwise after each convolution, retaining positive responses and zeroing negative ones.

Local max pooling takes the strongest response in each 2 × 2 window independently per channel. Global max pooling reduces an entire feature map to its largest value. It therefore preserves the strength of a feature’s best response and discards its location.

The dense layer combines the 64 pooled features into a logit z. The sigmoid 1/(1 + exp(−z)) converts it to a score between zero and one for the zigzag class. Binary cross-entropy trains the score against binary labels. Validation ROC-AUC evaluates how well the continuous scores rank positives above negatives across thresholds.

## Batches, epochs, and steps

The basic CNN uses Adam for 15 epochs with batch size 32. Each epoch visits 1,293 fitting images in ceiling(1,293/32) = 41 optimizer steps, or 615 scheduled updates across 15 epochs. The final fitting batch has 13 images. Validation uses 324 images in 11 batches at the same batch size and performs no optimizer updates.

The [augmented CNN](../notebooks/03_augmented_CNN.ipynb) exposes eight orientations per fitting image, so an epoch is configured for ceiling(10,344/32) = 324 steps, or 4,860 scheduled updates. Validation stays at 324 original images. This comparison therefore changes both training views and the update budget.

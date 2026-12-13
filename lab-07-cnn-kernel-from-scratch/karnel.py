"""Step-by-step CNN forward pass on a 3x3 toy image using NumPy."""

import numpy as np

CLASSES = ["bird", "cat", "dog"]


def main() -> None:
    np.set_printoptions(linewidth=150, suppress=True, precision=4)

    # Step 0: Input 3x3 image
    img = np.array(
        [[10, 50, 200], [20, 60, 180], [30, 70, 220]],
        dtype=np.float32,
    )
    print("STEP 0: INPUT IMAGE (3x3)\n", img)

    # Step 1: Normalize pixel intensities to [0, 1]
    x = img / 255.0
    print("\nSTEP 1: NORMALIZE (divide by 255)\n", x)

    # Step 2: 2D Convolution with Sobel-X kernel (zero-padded)
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    flipped_kernel = np.flipud(np.fliplr(kernel))
    print("\nSTEP 2: KERNEL (Sobel X)\n", kernel, "\nflipped:\n", flipped_kernel)

    padded = np.pad(x, 1)
    print("\nzero-padded (5x5):\n", padded)

    conv = np.zeros_like(x)
    for i in range(3):
        for j in range(3):
            region = padded[i : i + 3, j : j + 3]
            conv[i, j] = np.sum(region * flipped_kernel)
            print(f"\n  pixel({i},{j}) region:\n{region}\n  sum(region*k) = {conv[i, j]:.4f}")
    print("\nCONV OUTPUT (feature map):\n", conv)

    # Step 3: ReLU activation
    relu = np.maximum(0.0, conv)
    print("\nSTEP 3: ReLU = max(0, x)\n", relu)

    # Step 4: Flatten feature map
    flat = relu.flatten()
    print("\nSTEP 4: FLATTEN (3x3 -> 9 numbers)\n", flat)

    # Step 5: Dense layer (hand-set toy weights)
    W = np.array([
        [0.0, 0.0, 0.9, 0.0, 0.0, 0.6, 0.0, 0.0, 0.5],  # bird
        [0.0, 0.0, 0.3, 0.0, 0.0, 0.2, 0.0, 0.0, 0.3],  # cat
        [0.0, 0.0, -0.4, 0.0, 0.0, -0.3, 0.0, 0.0, -0.2],  # dog
    ])
    b = np.array([0.0, 0.2, 0.3])
    logits = W @ flat + b
    print("\nSTEP 5: DENSE LAYER  logits = W @ flat + b")
    print("W (3x9):\n", W)
    print("b:", b)
    for label, logit in zip(CLASSES, logits):
        print(f"  {label:5s} logit = {logit:.4f}")

    # Step 6: Softmax probabilities
    exp_logits = np.exp(logits - logits.max())
    probs = exp_logits / exp_logits.sum()
    print("\nSTEP 6: SOFTMAX = exp(l)/sum(exp(l))")
    print("  exp values:", exp_logits)
    for label, prob in zip(CLASSES, probs):
        print(f"  {label:5s} probability = {prob:.4f}  ({prob * 100:.1f}%)")

    # Step 7: Argmax prediction
    print("\nSTEP 7: PREDICTION =", CLASSES[int(np.argmax(probs))].upper())


if __name__ == "__main__":
    main()

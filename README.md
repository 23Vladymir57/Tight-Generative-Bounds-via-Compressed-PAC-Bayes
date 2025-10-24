# Compressed Flow Matching on MNIST

**Research/Experimental Project**: Implementation and evaluation of compressed flow matching for image generation on the MNIST dataset, with a focus on parameter-space compression to improve generalization.

---

## Description

This project implements **compressed flow matching**, where compression is applied in the **parameter space** of the model. The primary goal is not to guarantee that generated samples will closely match the true data distribution, but rather to ensure that the **training and validation distances are closely aligned**. This approach aims to reduce overfitting and improve the model's generalization by constraining the parameter space, leading to more consistent performance across training and validation sets.

By compressing the parameter space, we seek to mitigate the gap between training and validation metrics, which is a common challenge in generative modeling. This method does not claim to produce samples that are statistically indistinguishable from real data, but instead focuses on achieving **stable and reliable generative performance** across different datasets splits.

---

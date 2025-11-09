# Label poisoning on CIFAR-10

This project investigates the **impact of label poisoning** on the performance of a Convolutional Neural Network (CNN) trained on CIFAR-10.

Label poisoning refers to **intentionally mislabeling a fraction of the training data** to simulate data corruption.

The idea of this project was inspired by Anthropic's paper on poisoning attacks against Large Language Models (https://arxiv.org/pdf/2510.07192), which shows that a small number of poisoned examples can degrade model performance. While that research focuses on Large Language Models (LLMs) and poisoning during pre-training, our methodology uses label flipping on an image classification task. Exploring this simpler case provides insight into how corruption in training labels affect model reliability.

The goal is to analyse how increasing the fraction of poisoned labels affects **loss, accuracy, f1 score, precision and recall, and confusion matrices**.

---

## Experiment Setup

-   **Dataset:** CIFAR-10
-   **Model:** ResNet-18
-   **Poisoning Method:** A fixed fraction of training samples have their labels randomly replaced with incorrect ones.
-   **Poison Fractions Tested:** 0%, 1%, 2%, 3%, 4%, 5%
-   **Number of runs:** 4 runs per poison fraction
-   **Number of epochs:** 15 epochs per run
-   **Optimiser:** Adam
-   **Batch Size:** 128
-   **Learning Rate:** 1e-3

I used CIFAR-10 as the dataset as it provides 60 000 RGB images across 10 classes, allowing a balance between complexity of images and runtime.

Also I chose ResNet-18 due to its proven performance on CIFAR-10 and so it would be easier for me to see how poisoning fractions affect its performance as it provides a strong baseline for comparisons.

The number of runs, epochs and batch size were mostly decided by my limited setup as training for more epochs would make training way too long, but also is enough to see the difference between each poison fraction. Also the number of runs was chosen because I felt like it was a middle man between 3 (small run time, but less reliable) and 5 (longer run time, but more reliable). Also batch size of 128 was chosen as it reduced runtime and still allowed 391 updates of parameters.

---

## Methods

Each experiment run went as follows:

-   1. A specific poison fraction is applied to the CIFAR-10 training set by randomly flipping the labels of each class by the poison fraction.
-   2. The model is trained from scratch for 15 epochs, and metrics (accuracy, loss, F1 score, precision, recall) are logged after each epoch.
-   3. After each run the metrics are saved to a csv file.
-   4. For each poison fraction, metrics are averaged over 4 runs to reduce the effect of randomness.

---

## Metrics

-   **Accuracy** is the overall percentage of correct predictions, but does not show how errors are distributed and so other class specific metrics (F1, Precision, Recall) are used.
-   **Loss (Cross-Entropy)** shows the difference between the model's predictions and the true values. Because the model is trained on some incorrect labels, the loss should decrease more slowly and settle at a higher value showing the model's "confusion".
-   **Precision** is calculated per class and measures how reliable the model's positive predictions are. Label poisoning should cause a drop in precision for each class as the poisoned training data teaches the model to associate features incorrectly, leading to more false positives (e.g, more frogs being predicted as dogs).
-   **Recall** measures the model's ability to identify all instances of a class. With poisoned labels, there should be a drop in recall because the model fails to learn all the unique features of each class, causing it to increase the number of false negatives(e.g, airplanes being misclassified as horses).
-   **F1 Score** is the harmonic mean of precision and recall. A decreasing F1 score shows that the poisoning isn't just causing random errors, but is harming the model's performance and ability to effectively learn each class.
-   **Confusion Matrix** visually reveals patterns of misclassifications, and can be used to see if poisoning causes random or specific confusion between classes which are similar (e.g, are cats more likely to be misclassified to dogs than airplanes due to similarities).

---

## Results

### 1. Test Accuracy

![Test Accuracy](/visualisations/accuracy_vs_poison.png)

As the fraction of poisoned labels increases, the test accuracy shows decreased performance and larger standard deviation across all the runs. 

Interestingly, for 5% poisoned (79.56%) it shows better performance than 2% poisoned (79.40%), 3% poisoned (79.00%) and 4% poisoned (79.00%) and comparable to 1% poisoned (79.60%). This may be due to the larger poison fraction causing training to be unstable for certain classes.

---

### 2. F1 Score 

![F1 Score](/visualisations/f1_vs_poison.png)

The F1 score closely follows the test accuracy trend, confirming that both precision and recall degrades slightly with increasing label corruption.

This shows that label poisoning does not only affect the overall accuracy but also the balance between false positives and false negatives.

---

### 3. Training Accuracy

![Training Accuracy](/visualisations/training_acc_all_poison.png)

Training accuracy curves show that higher poison fractions slow down learning and reduce final training performance.

---

### 4. Training Loss

![Training Loss](/visualisations/training_loss_all_poison.png)

Training loss decreases more slowly as poisoning increases, showing that the network struggles to fit corrupted data.

---

### 5. Precision & Recall

Precision and recall were computed per class for each poison fraction. Rather than showing each figure individually, all precision & recall plots are saved in a folder:

![Precision & Recall folder](/visualisations/precisionRecall/)

-   Precision and recall generally decrease as the poison fraction increases.
-   Even small poisoning fractions slightly reduce precision and recall, showing the model becomes more prone to false positives and false negatives.

---

### 6. Confusion Matrices

For each poison fraction, two confusion matrices were generated:
-   Counts: Shows the number of predictions per class.
-   Normalised: Each row is normalised to sum to 100%, showing per class percentages.

All confusion matrices are saved in a folder:

![Confusion Matrices](/visualisations/confusionMatrix/)

-   Normalised matrices highlight which classes are most affected by label poisoning.
-   Misclassifications increase as the poison fraction rises.

## Conclusion

-   **Model resilience:** The CNN demonstrates resilience to small poisoning levels (<3%), with only small accuracy drops.
-   **Learning Impact:** Any amount of poisoning affects convergence speed and final accuracy.
-   **Conclusion:** Label poisoning, even at low levels, can subtly degrade CNN performance and stability.

## Limitations of this project

A big limitation in my opinion is the small number of epochs (15) due to runtime constraints as i mentioned in the methodolgy section, as more epochs might have shown if the model could eventually overcome some the label poisoning, although it would most likely be because of overfitting and the model "memorising".

The label flipping was completely random. It might have been better to do targeted poisoning (For example always changing frog to horse) which would be more realistic as mislabeling of data is probably more likely to affect certain classes then all classes by the same amount. And mislabelling for malicious intent would probably be targeted at a certain class to change a model's behaviour.
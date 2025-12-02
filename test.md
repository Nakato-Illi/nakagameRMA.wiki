svm_training_inputs.txt:
10 10
11 12
9 11
8 10
11 9
12 11
5 4
6 5
7 4.5
10 3
6 15
8 16
10.5 15.5
11 17

svm_training_targets.txt:
1
1
1
1
1
1
-1
-1
-1
-1
-1
-1
-1
-1

svm_test_inputs.txt
8 6
5 10
10 16

Kannst du die Aufgane nochmal ausfühlicher aufschreiben und auch einen graphen wiedergeben, als würde ich das wirklich programmieren?

Exercise 3 (Nonlinear SVM):
a) The files svm_training_inputs.txt and svm_training_targets.txt contain training data and target labels, respectively, for a classifier in two dimensions. The file svm_test_inputs.txt contains test data.

i.	Plot the training and test data in a two-dimensional plot, indicating the target labels of the training data. In this plot, draw a potential decision boundary separating the two classes. Guess the classification result for the three test patterns.

Answer:
Plot containing training and test data including labels (training data: target labels,
test data: your expectation of predicted labels according to your guessed decision
boundary) and your expected decision boundary (guess):


ii.	 Train a non-linear SVM by specifying the kernel and the kernel parameters in the script NonlinearSVM_2d.py. Report the kernel parameters and provide a screenshot of the output for at least two different settings of the kernel / kernel parameters. For each setting of the kernel (parameters), provide the classification results for the three test patterns.
Answer:

Screenshots of outputs for at least two different kernel settings

wie würden die 2 Differen Kernal settings aussehen?:

ich habe diesen code gefunden der gut zu der Aufgabe Passen könnte:
import matplotlib.pyplot as plt
import numpy as np

X = np.array(
    [
        [0.4, -0.7],
        [-1.5, -1.0],
        [-1.4, -0.9],
        [-1.3, -1.2],
        [-1.1, -0.2],
        [-1.2, -0.4],
        [-0.5, 1.2],
        [-1.5, 2.1],
        [1.0, 1.0],
        [1.3, 0.8],
        [1.2, 0.5],
        [0.2, -2.0],
        [0.5, -2.4],
        [0.2, -2.3],
        [0.0, -2.7],
        [1.3, 2.1],
    ]
)

y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])

# Plotting settings
fig, ax = plt.subplots(figsize=(4, 3))
x_min, x_max, y_min, y_max = -3, 3, -3, 3
ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max))

# Plot samples by color and add legend
scatter = ax.scatter(X[:, 0], X[:, 1], s=150, c=y, label=y, edgecolors="k")
ax.legend(*scatter.legend_elements(), loc="upper right", title="Classes")
ax.set_title("Samples in two-dimensional feature space")
plt.show()

from sklearn import svm
from sklearn.inspection import DecisionBoundaryDisplay


def plot_training_data_with_decision_boundary(
    kernel, ax=None, long_title=True, support_vectors=True
):
    # Train the SVC
    clf = svm.SVC(kernel=kernel, gamma=2).fit(X, y)

    # Settings for plotting
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3))
    x_min, x_max, y_min, y_max = -3, 3, -3, 3
    ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max))

    # Plot decision boundary and margins
    common_params = {"estimator": clf, "X": X, "ax": ax}
    DecisionBoundaryDisplay.from_estimator(
        **common_params,
        response_method="predict",
        plot_method="pcolormesh",
        alpha=0.3,
    )
    DecisionBoundaryDisplay.from_estimator(
        **common_params,
        response_method="decision_function",
        plot_method="contour",
        levels=[-1, 0, 1],
        colors=["k", "k", "k"],
        linestyles=["--", "-", "--"],
    )

    if support_vectors:
        # Plot bigger circles around samples that serve as support vectors
        ax.scatter(
            clf.support_vectors_[:, 0],
            clf.support_vectors_[:, 1],
            s=150,
            facecolors="none",
            edgecolors="k",
        )

    # Plot samples by color and add legend
    ax.scatter(X[:, 0], X[:, 1], c=y, s=30, edgecolors="k")
    ax.legend(*scatter.legend_elements(), loc="upper right", title="Classes")
    if long_title:
        ax.set_title(f" Decision boundaries of {kernel} kernel in SVC")
    else:
        ax.set_title(kernel)

    if ax is None:
        plt.show()
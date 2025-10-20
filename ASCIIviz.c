/*
    Simple Neural Network Trainer and ASCII Visualizer
    -------------------------------------------------
    - Reads numeric data from "data.csv" (two columns: input, output)
    - Trains a 1-hidden-layer neural network (1→8→1)
    - Prints ASCII graph of training loss
    - Demonstrates AI + Automation + Visualization in a single C file

    Compile:
        gcc -O2 nn_visualizer.c -lm -o nn_visualizer
    Run:
        ./nn_visualizer
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#define HIDDEN 8
#define EPOCHS 500
#define LEARNING_RATE 0.01
#define MAX_DATA 1000

typedef struct {
    double x, y;
} Sample;

Sample data[MAX_DATA];
int n = 0;

// Activation functions
double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
double dsigmoid(double y) { return y * (1 - y); }

// Random helper
double randf(double a, double b) { return a + (b - a) * ((double)rand() / RAND_MAX); }

// Neural net weights
double w1[HIDDEN], b1[HIDDEN];
double w2[HIDDEN], b2;

// Read CSV data
void load_data(const char *fname) {
    FILE *f = fopen(fname, "r");
    if (!f) { perror("data.csv not found"); exit(1); }
    while (fscanf(f, "%lf,%lf", &data[n].x, &data[n].y) == 2 && n < MAX_DATA) n++;
    fclose(f);
}

// ASCII chart
void ascii_chart(double *losses, int len) {
    double max = losses[0], min = losses[0];
    for (int i = 1; i < len; i++) {
        if (losses[i] > max) max = losses[i];
        if (losses[i] < min) min = losses[i];
    }
    int height = 15;
    printf("\nTraining Loss Chart:\n\n");
    for (int h = height; h >= 0; h--) {
        double thresh = min + (max - min) * h / height;
        printf("%6.3f | ", thresh);
        for (int i = 0; i < len; i++) {
            if (losses[i] >= thresh)
                printf("*");
            else
                printf(" ");
        }
        printf("\n");
    }
    printf("         ");
    for (int i = 0; i < len; i += 10) printf("|");
    printf("\n         ");
    for (int i = 0; i < len; i += 10) printf("%d", i / 10);
    printf("\n");
}

int main() {
    srand(time(0));
    load_data("data.csv");
    printf("Loaded %d samples.\n", n);

    // Init weights
    for (int i = 0; i < HIDDEN; i++) {
        w1[i] = randf(-1, 1);
        b1[i] = randf(-1, 1);
    }
    for (int i = 0; i < HIDDEN; i++) w2[i] = randf(-1, 1);
    b2 = randf(-1, 1);

    double losses[EPOCHS];

    // Training loop
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        double total_loss = 0;
        for (int i = 0; i < n; i++) {
            double x = data[i].x, y_true = data[i].y;

            // Forward
            double h[HIDDEN];
            for (int j = 0; j < HIDDEN; j++)
                h[j] = sigmoid(w1[j] * x + b1[j]);

            double y_pred = b2;
            for (int j = 0; j < HIDDEN; j++)
                y_pred += h[j] * w2[j];
            y_pred = sigmoid(y_pred);

            double loss = (y_true - y_pred) * (y_true - y_pred);
            total_loss += loss;

            // Backprop
            double dloss_dypred = -2 * (y_true - y_pred);
            double dypred_dz2 = dsigmoid(y_pred);
            double dz2_dh[HIDDEN];
            for (int j = 0; j < HIDDEN; j++) dz2_dh[j] = w2[j];

            double delta2 = dloss_dypred * dypred_dz2;

            for (int j = 0; j < HIDDEN; j++)
                w2[j] -= LEARNING_RATE * delta2 * h[j];
            b2 -= LEARNING_RATE * delta2;

            // Hidden layer update
            for (int j = 0; j < HIDDEN; j++) {
                double dh_dz1 = dsigmoid(h[j]);
                double delta1 = delta2 * dz2_dh[j] * dh_dz1;
                w1[j] -= LEARNING_RATE * delta1 * x;
                b1[j] -= LEARNING_RATE * delta1;
            }
        }

        losses[epoch] = total_loss / n;
        if (epoch % 50 == 0)
            printf("Epoch %d, Loss=%.6f\n", epoch, losses[epoch]);
    }

    ascii_chart(losses, EPOCHS);

    // Prediction example
    printf("\nPredictions:\n");
    for (int i = 0; i < 5 && i < n; i++) {
        double x = data[i].x;
        double h[HIDDEN];
        for (int j = 0; j < HIDDEN; j++)
            h[j] = sigmoid(w1[j] * x + b1[j]);
        double y_pred = b2;
        for (int j = 0; j < HIDDEN; j++)
            y_pred += h[j] * w2[j];
        y_pred = sigmoid(y_pred);
        printf("x=%.3f -> predicted=%.3f, actual=%.3f\n", x, y_pred, data[i].y);
    }

    return 0;
}

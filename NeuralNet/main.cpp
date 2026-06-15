// simple neural network in c++ idk
// input -> hidden -> output, learns xor or whatever

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>

// squashes numbers so they dont go insane
double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double sigmoidDerivative(double x) {
    // x already went through sigmoid btw dont mess this up
    return x * (1.0 - x);
}

// random number between -1 and 1, who cares
double randomWeight() {
    return (static_cast<double>(std::rand()) / RAND_MAX) * 2.0 - 1.0;
}

class NeuralNetwork {
public:
    NeuralNetwork(int inputSize, int hiddenSize, int outputSize, double learningRate)
        : inputSize_(inputSize),
          hiddenSize_(hiddenSize),
          outputSize_(outputSize),
          learningRate_(learningRate)
    {
        // throw random garbage in, it figures itself out somehow
        weightsIH_.resize(hiddenSize_, std::vector<double>(inputSize_));
        weightsHO_.resize(outputSize_, std::vector<double>(hiddenSize_));
        biasH_.resize(hiddenSize_);
        biasO_.resize(outputSize_);

        for (int i = 0; i < hiddenSize_; ++i) {
            for (int j = 0; j < inputSize_; ++j)
                weightsIH_[i][j] = randomWeight();
            biasH_[i] = randomWeight();
        }
        for (int i = 0; i < outputSize_; ++i) {
            for (int j = 0; j < hiddenSize_; ++j)
                weightsHO_[i][j] = randomWeight();
            biasO_[i] = randomWeight();
        }
    }

    // shove numbers through and see what falls out the other end
    std::vector<double> feedForward(const std::vector<double>& input) {
        hidden_.assign(hiddenSize_, 0.0);
        for (int i = 0; i < hiddenSize_; ++i) {
            double sum = biasH_[i];
            for (int j = 0; j < inputSize_; ++j)
                sum += weightsIH_[i][j] * input[j];
            hidden_[i] = sigmoid(sum);
        }

        std::vector<double> output(outputSize_, 0.0);
        for (int i = 0; i < outputSize_; ++i) {
            double sum = biasO_[i];
            for (int j = 0; j < hiddenSize_; ++j)
                sum += weightsHO_[i][j] * hidden_[j];
            output[i] = sigmoid(sum);
        }
        output_ = output;
        return output;
    }

    // the part where it actually learns, math voodoo
    void train(const std::vector<double>& input, const std::vector<double>& target) {
        feedForward(input);

        // how wrong are we lol
        std::vector<double> outputErrors(outputSize_);
        for (int i = 0; i < outputSize_; ++i)
            outputErrors[i] = (target[i] - output_[i]) * sigmoidDerivative(output_[i]);

        // blame the hidden neurons too
        std::vector<double> hiddenErrors(hiddenSize_, 0.0);
        for (int i = 0; i < hiddenSize_; ++i) {
            double error = 0.0;
            for (int j = 0; j < outputSize_; ++j)
                error += outputErrors[j] * weightsHO_[j][i];
            hiddenErrors[i] = error * sigmoidDerivative(hidden_[i]);
        }

        // nudge the weights a tiny bit
        for (int i = 0; i < outputSize_; ++i) {
            for (int j = 0; j < hiddenSize_; ++j)
                weightsHO_[i][j] += learningRate_ * outputErrors[i] * hidden_[j];
            biasO_[i] += learningRate_ * outputErrors[i];
        }

        // and these ones too
        for (int i = 0; i < hiddenSize_; ++i) {
            for (int j = 0; j < inputSize_; ++j)
                weightsIH_[i][j] += learningRate_ * hiddenErrors[i] * input[j];
            biasH_[i] += learningRate_ * hiddenErrors[i];
        }
    }

private:
    int inputSize_, hiddenSize_, outputSize_;
    double learningRate_;
    std::vector<std::vector<double>> weightsIH_, weightsHO_;
    std::vector<double> biasH_, biasO_;
    std::vector<double> hidden_, output_;
};

int main() {
    std::srand(static_cast<unsigned>(std::time(nullptr)));

    // 2 in, 4 in the middle, 1 out
    NeuralNetwork nn(2, 4, 1, 0.5);

    // xor stuff, the thing every tutorial uses
    std::vector<std::vector<double>> inputs = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1}
    };
    std::vector<std::vector<double>> targets = {
        {0}, {1}, {1}, {0}
    };

    // run it a billion times until it gets a clue
    const int epochs = 10000;
    for (int e = 0; e < epochs; ++e) {
        for (size_t i = 0; i < inputs.size(); ++i)
            nn.train(inputs[i], targets[i]);
    }

    // ok did it work or nah
    std::cout << "Results after training (XOR problem):\n";
    std::cout << "-------------------------------------\n";
    for (size_t i = 0; i < inputs.size(); ++i) {
        std::vector<double> out = nn.feedForward(inputs[i]);
        std::cout << inputs[i][0] << " XOR " << inputs[i][1]
                  << " = " << out[0]
                  << "  (rounded: " << (out[0] > 0.5 ? 1 : 0) << ")\n";
    }

    return 0;
}

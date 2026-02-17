#include <vector>
#include <random>
#include <cstdio>
#include <cmath>

float randf(float min = -1.0f, float max = 1.0f){
    static std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<float> dist(min, max);
    return dist(gen);
}

struct Neuron {
    std::vector<float> weights;
    float bias;
    float value = 0.0f;
    float error = 0.0f;

    Neuron(size_t inputs){
        bias = randf();
        weights.resize(inputs);
        for (float& w : weights)
            w = randf();
    }

    void reset(){
        value = 0.0f;
        error = 0.0f;
    }

    void feed(float input, size_t index){
        value += input * weights[index];
    }

    void activate(){
        value += bias;
        value = 1.0f / (1.0f + std::exp(-value));
    }

    float derivative() const {
        return value * (1.0f - value);
    }
};

struct Brain {
    std::vector<float> input_layer;
    std::vector<std::vector<Neuron>> hidden_layers;
    std::vector<Neuron> output_layer;

    float lr = 0.1f;

    Brain(size_t inputs,
          const std::vector<size_t>& hidden,
          size_t outputs)
    {
        input_layer.resize(inputs);

        size_t prev = inputs;

        for (size_t l = 0; l < hidden.size(); l++){
            hidden_layers.emplace_back();
            for (size_t n = 0; n < hidden[l]; n++)
                hidden_layers.back().emplace_back(prev);
            prev = hidden[l];
        }

        for (size_t o = 0; o < outputs; o++)
            output_layer.emplace_back(prev);
    }

    std::vector<float> forward(const std::vector<float>& input){
        input_layer = input;

        for (auto& n : hidden_layers[0]){
            n.reset();
            for (size_t i = 0; i < input_layer.size(); i++)
                n.feed(input_layer[i], i);
            n.activate();
        }

        for (size_t l = 1; l < hidden_layers.size(); l++){
            for (auto& n : hidden_layers[l]){
                n.reset();
                for (size_t i = 0; i < hidden_layers[l-1].size(); i++)
                    n.feed(hidden_layers[l-1][i].value, i);
                n.activate();
            }
        }

        for (auto& o : output_layer){
            o.reset();
            for (size_t i = 0; i < hidden_layers.back().size(); i++)
                o.feed(hidden_layers.back()[i].value, i);
            o.value += o.bias;
        }

        std::vector<float> out;
        for (auto& o : output_layer)
            out.push_back(o.value);

        return out;
    }

    float backward(const std::vector<float>& target){
        float loss = 0.0f;

        for (size_t i = 0; i < output_layer.size(); i++){
            auto& o = output_layer[i];
            float diff = o.value - target[i];
            o.error = diff;
            loss += diff * diff;
        }

        loss /= output_layer.size();

        for (int l = (int)hidden_layers.size() - 1; l >= 0; l--){
            auto& layer = hidden_layers[l];
            auto& next = (l == (int)hidden_layers.size() - 1)
                       ? output_layer
                       : hidden_layers[l + 1];

            for (size_t i = 0; i < layer.size(); i++){
                float sum = 0.0f;
                for (auto& n : next)
                    sum += n.error * n.weights[i];

                layer[i].error = sum * layer[i].derivative();
            }
        }

        return loss;
    }

    void update(){
        for (size_t l = 0; l < hidden_layers.size(); l++){
            auto& layer = hidden_layers[l];
            auto prev = (l == 0) ? input_layer
                                 : get_values(hidden_layers[l - 1]);

            for (auto& n : layer){
                for (size_t i = 0; i < n.weights.size(); i++)
                    n.weights[i] -= lr * n.error * prev[i];
                n.bias -= lr * n.error;
            }
        }

        auto prev = get_values(hidden_layers.back());
        for (auto& o : output_layer){
            for (size_t i = 0; i < o.weights.size(); i++)
                o.weights[i] -= lr * o.error * prev[i];
            o.bias -= lr * o.error;
        }
    }

    float train(const std::vector<float>& input,
                const std::vector<float>& target)
    {
        forward(input);
        float loss = backward(target);
        update();
        return loss;
    }

    static std::vector<float> get_values(const std::vector<Neuron>& layer){
        std::vector<float> v;
        for (auto& n : layer)
            v.push_back(n.value);
        return v;
    }
};

int main(){
    Brain brain(2, {4, 4}, 1);

    for (int epoch = 0; epoch < 5000; epoch++){
        float loss = 0.0f;

        loss += brain.train({0.0, 0.0}, {0.0});
        loss += brain.train({1.0, 0.0}, {1.0});
        loss += brain.train({0.0, 1.0}, {1.0});
        loss += brain.train({1.0, 1.0}, {0.0});

        loss /= 4.0f;

        if (epoch % 100 == 0)
            printf("epoch %d loss: %f\n", epoch, loss);
    }

    printf("\n");

    auto out = brain.forward({0.0, 0.0});
    printf("0 xor 0 = %f\n", out[0]);

    out = brain.forward({1.0, 0.0});
    printf("1 xor 0 = %f\n", out[0]);

    out = brain.forward({0.0, 1.0});
    printf("0 xor 1 = %f\n", out[0]);

    out = brain.forward({1.0, 1.0});
    printf("1 xor 1 = %f\n", out[0]);
}


/**
 * Represents a layer in the neural network with a given number of neurons.
 * Stores activations for each neuron in the layer.
 */
class Layer {
  constructor(size) {
    this.size = size;
    this.activations = new Array(size).fill(0); // Initialize activations to zero
  }
}

/**
 * Simple feedforward neural network with 3 layers:
 * input, hidden, and output.
 * Randomly initializes weights for connections between layers.
 */
class NeuralNetwork {
  constructor(inputSize, hiddenSize, outputSize) {
    this.inputLayer = new Layer(inputSize);
    this.hiddenLayer = new Layer(hiddenSize);
    this.outputLayer = new Layer(outputSize);

    // Initialize weights from input layer to hidden layer
    this.weightsInputHidden = [];
    for (let i = 0; i < inputSize; i++) {
      this.weightsInputHidden[i] = [];
      for (let j = 0; j < hiddenSize; j++) {
        // Weights initialized randomly between 0 and 1, rounded to 2 decimals
        this.weightsInputHidden[i][j] = Math.random().toFixed(2);
      }
    }

    // Initialize weights from hidden layer to output layer
    this.weightsHiddenOutput = [];
    for (let i = 0; i < hiddenSize; i++) {
      this.weightsHiddenOutput[i] = [];
      for (let j = 0; j < outputSize; j++) {
        this.weightsHiddenOutput[i][j] = Math.random().toFixed(2);
      }
    }
  }

  /**
   * Activation function ReLU (Rectified Linear Unit).
   * Returns input if positive, otherwise 0.
   */
  activate(x) {
    return Math.max(0, x);
  }

  /**
   * Performs a forward pass through the network.
   * Calculates activations for hidden and output layers step-by-step,
   * logging detailed information via the logger.
   * @param {number[]} inputArray - Array of input values (length = inputSize)
   * @param {Logger} logger - Logger instance for detailed step output
   * @returns {number[]} - Output layer activations
   */
  forward(inputArray, logger) {
    this.inputLayer.activations = inputArray;
    logger.log("=== Forward Pass Started ===\n");
    logger.log("Input layer activations: " + inputArray.map(v => v.toFixed(2)).join(", ") + "\n");

    // Calculate activations for hidden layer neurons
    for (let j = 0; j < this.hiddenLayer.size; j++) {
      let sum = 0;
      logger.log(`-- Calculating Hidden Neuron ${j + 1} --`);
      for (let i = 0; i < this.inputLayer.size; i++) {
        const product = this.inputLayer.activations[i] * this.weightsInputHidden[i][j];
        logger.log(`Input[${i + 1}] (${this.inputLayer.activations[i].toFixed(2)}) * WeightInputHidden[${i + 1}][${j + 1}] (${this.weightsInputHidden[i][j]}) = ${product.toFixed(2)}`);
        sum += product;
      }
      this.hiddenLayer.activations[j] = this.activate(sum);
      logger.log(`Sum: ${sum.toFixed(2)} -> Activation (ReLU): ${this.hiddenLayer.activations[j].toFixed(2)}\n`);
    }

    // Calculate activations for output layer neurons
    for (let k = 0; k < this.outputLayer.size; k++) {
      let sum = 0;
      logger.log(`-- Calculating Output Neuron ${k + 1} --`);
      for (let j = 0; j < this.hiddenLayer.size; j++) {
        const product = this.hiddenLayer.activations[j] * this.weightsHiddenOutput[j][k];
        logger.log(`Hidden[${j + 1}] (${this.hiddenLayer.activations[j].toFixed(2)}) * WeightHiddenOutput[${j + 1}][${k + 1}] (${this.weightsHiddenOutput[j][k]}) = ${product.toFixed(2)}`);
        sum += product;
      }
      this.outputLayer.activations[k] = this.activate(sum);
      logger.log(`Sum: ${sum.toFixed(2)} -> Activation (ReLU): ${this.outputLayer.activations[k].toFixed(2)}\n`);
    }

    logger.log("Output layer activations: " + this.outputLayer.activations.map(v => v.toFixed(2)).join(", "));
    logger.log("\n=== Forward Pass Completed ===");
    return this.outputLayer.activations;
  }
}

/**
 * Simple logger class to output messages to a DOM element.
 */
class Logger {
  constructor(element) {
    this.el = element;
  }
  log(message) {
    this.el.textContent += message + "\n";
    this.el.scrollTop = this.el.scrollHeight;
  }
  clear() {
    this.el.textContent = "";
  }
}

// Network sizes
const inputSize = 3;
const hiddenSize = 4;
const outputSize = 2;

// Create the neural network
const nn = new NeuralNetwork(inputSize, hiddenSize, outputSize);

// DOM elements
const inputsDiv = document.getElementById("inputs");
const networkDiv = document.getElementById("network");
const logDiv = document.getElementById("log");
const logger = new Logger(logDiv);

/**
 * Creates sliders for input layer to set input values interactively.
 */
function createInputSliders() {
  inputsDiv.innerHTML = "";
  for (let i = 0; i < inputSize; i++) {
    const container = document.createElement("div");
    container.className = "input-slider";

    const label = document.createElement("label");
    label.textContent = `Input ${i + 1}`;
    label.htmlFor = `input${i}`;

    const slider = document.createElement("input");
    slider.type = "range";
    slider.min = 0;
    slider.max = 1;
    slider.step = 0.01;
    slider.value = 0;
    slider.id = `input${i}`;

    const valueDisplay = document.createElement("span");
    valueDisplay.textContent = slider.value;

    slider.addEventListener("input", () => {
      valueDisplay.textContent = slider.value;
    });

    container.appendChild(label);
    container.appendChild(slider);
    container.appendChild(valueDisplay);
    inputsDiv.appendChild(container);
  }
}

/**
 * Creates visual representations of the three network layers.
 */
function createNetworkLayers() {
  networkDiv.innerHTML = "";

  const inputLayerDiv = createLayerDiv(inputSize, "Input Layer");
  const hiddenLayerDiv = createLayerDiv(hiddenSize, "Hidden Layer");
  const outputLayerDiv = createLayerDiv(outputSize, "Output Layer");

  networkDiv.appendChild(inputLayerDiv);
  networkDiv.appendChild(hiddenLayerDiv);
  networkDiv.appendChild(outputLayerDiv);

  return { inputLayerDiv, hiddenLayerDiv, outputLayerDiv };
}

/**
 * Creates a div with neurons for a layer.
 * @param {number} size Number of neurons
 * @param {string} title Layer title
 * @returns {HTMLElement}
 */
function createLayerDiv(size, title) {
  const layerDiv = document.createElement("div");
  layerDiv.className = "layer";

  const titleEl = document.createElement("h3");
  titleEl.textContent = title;
  layerDiv.appendChild(titleEl);

  for (let i = 0; i < size; i++) {
    const neuronDiv = document.createElement("div");
    neuronDiv.className = "neuron";
    neuronDiv.textContent = i + 1;
    layerDiv.appendChild(neuronDiv);
  }

  return layerDiv;
}

const layers = createNetworkLayers();

/**
 * Animates the forward pass, coloring neurons based on activations,
 * and logs detailed computation steps.
 * @param {number[]} inputValues 
 */
async function animateForward(inputValues) {
  logger.clear();

  layers.inputLayerDiv = layers.inputLayerDiv || networkDiv.querySelector(".layer:nth-child(1)");
  layers.hiddenLayerDiv = layers.hiddenLayerDiv || networkDiv.querySelector(".layer:nth-child(2)");
  layers.outputLayerDiv = layers.outputLayerDiv || networkDiv.querySelector(".layer:nth-child(3)");

  // Visualize input layer activations
  for (let i = 0; i < inputSize; i++) {
    const neuron = layers.inputLayerDiv.children[i + 1];
    neuron.style.backgroundColor = `rgb(0, ${Math.floor(inputValues[i] * 255)}, 0)`;
    neuron.classList.add("active");
  }

  nn.inputLayer.activations = inputValues;

  await sleep(1000);

  // Calculate and animate hidden layer neurons
  for (let j = 0; j < hiddenSize; j++) {
    let sum = 0;
    logger.log(`-- Hidden Neuron ${j + 1} Computation --`);
    for (let i = 0; i < inputSize; i++) {
      const val = inputValues[i] * nn.weightsInputHidden[i][j];
      logger.log(`Input[${i + 1}] (${inputValues[i].toFixed(2)}) * WeightInputHidden[${i + 1}][${j + 1}] (${nn.weightsInputHidden[i][j]}) = ${val.toFixed(2)}`);
      sum += val;
    }
    const activation = nn.activate(sum);
    nn.hiddenLayer.activations[j] = activation;
    logger.log(`Sum: ${sum.toFixed(2)} -> Activation (ReLU): ${activation.toFixed(2)}\n`);

    const neuron = layers.hiddenLayerDiv.children[j + 1];
    neuron.style.backgroundColor = `rgb(${Math.floor(activation * 128)}, 0, ${Math.floor(activation * 255)})`;
    neuron.classList.add("active");

    await sleep(800);
  }

  await sleep(500);

  // Calculate and animate output layer neurons
  for (let k = 0; k < outputSize; k++) {
    let sum = 0;
    logger.log(`-- Output Neuron ${k + 1} Computation --`);
    for (let j = 0; j < hiddenSize; j++) {
      const val = nn.hiddenLayer.activations[j] * nn.weightsHiddenOutput[j][k];
      logger.log(`Hidden[${j + 1}] (${nn.hiddenLayer.activations[j].toFixed(2)}) * WeightHiddenOutput[${j + 1}][${k + 1}] (${nn.weightsHiddenOutput[j][k]}) = ${val.toFixed(2)}`);
      sum += val;
    }
    const activation = nn.activate(sum);
    nn.outputLayer.activations[k] = activation;
    logger.log(`Sum: ${sum.toFixed(2)} -> Activation (ReLU): ${activation.toFixed(2)}\n`);

    const neuron = layers.outputLayerDiv.children[k + 1];
    neuron.style.backgroundColor = `rgb(${Math.floor(activation * 255)}, ${Math.floor(activation * 128)}, 0)`;
    neuron.classList.add("active");

    await sleep(800);
  }

  logger.log("=== Forward Pass Completed ===");
}

/**
 * Helper function for animation delays
 * @param {number} ms Milliseconds to wait
 */
function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

// Event listener for Run button
document.getElementById("runBtn").addEventListener("click", () => {
  const inputValues = [];
  for (let i = 0; i < inputSize; i++) {
    const slider = document.getElementById(`input${i}`);
    inputValues.push(parseFloat(slider.value));
  }
  animateForward(inputValues);
});

// Initialize input sliders on page load
createInputSliders();

import numpy as np


class Module(object):
    def init(self):
        self.output = None
        self.gradInput = None
        self.training = True

    def forward(self, input):
        return self.updateOutput(input)

    def backward(self, input, gradOutput):
        self.updateGradInput(input, gradOutput)
        self.accGradParameters(input, gradOutput)
        return self.gradInput

    def updateOutput(self, input):
        raise NotImplementedError

    def updateGradInput(self, input, gradOutput):
        raise NotImplementedError

    def accGradParameters(self, input, gradOutput):
        pass

    def zeroGradParameters(self):
        pass

    def getParameters(self):
        return []

    def getGradParameters(self):
        return []

    def train(self):
        self.training = True

    def evaluate(self):
        self.training = False

    def repr(self):
        return "Module"

    def __repr__(self):
        return self.repr()


class Sequential(Module):
    def init(self):
        super(Sequential, self).init()
        self.modules = []

    def add(self, module):
        self.modules.append(module)

    def updateOutput(self, input):
        result = input

        for module in self.modules:
            result = module.forward(result)

        self.output = result
        return self.output

    def backward(self, input, gradOutput):
        values = [input]
        result = input

        for module in self.modules:
            result = module.forward(result)
            values.append(result)

        result = gradOutput

        for i in range(len(self.modules) - 1, -1, -1):
            result = self.modules[i].backward(values[i], result)

        self.gradInput = result
        return self.gradInput

    def zeroGradParameters(self):
        for module in self.modules:
            module.zeroGradParameters()

    def getParameters(self):
        return [module.getParameters() for module in self.modules]

    def getGradParameters(self):
        return [module.getGradParameters() for module in self.modules]

    def train(self):
        self.training = True

        for module in self.modules:
            module.train()

    def evaluate(self):
        self.training = False

        for module in self.modules:
            module.evaluate()

    def repr(self):
        return "".join(str(module) + "\n" for module in self.modules)

    def getitem(self, index):
        return self.modules[index]


class Linear(Module):
    def init(self, n_in, n_out):
        super(Linear, self).init()

        stdv = 1.0 / np.sqrt(n_in)

        self.W = np.random.uniform(
            -stdv,
            stdv,
            size=(n_out, n_in)
        )

        self.b = np.random.uniform(
            -stdv,
            stdv,
            size=n_out
        )

        self.gradW = np.zeros_like(self.W)
        self.gradb = np.zeros_like(self.b)

    def updateOutput(self, input):
        self.output = np.dot(input, self.W.T) + self.b
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = np.dot(gradOutput, self.W)
        return self.gradInput

    def accGradParameters(self, input, gradOutput):
        self.gradW += np.dot(gradOutput.T, input)
        self.gradb += np.sum(gradOutput, axis=0)

    def zeroGradParameters(self):
        self.gradW.fill(0)
        self.gradb.fill(0)

    def getParameters(self):
        return [self.W, self.b]

    def getGradParameters(self):
        return [self.gradW, self.gradb]

    def repr(self):
        shape = self.W.shape
        return "Linear %d -> %d" % (shape[1], shape[0])


class SoftMax(Module):
    def init(self):
        super(SoftMax, self).init()

    def updateOutput(self, input):
        shifted = input - input.max(axis=1, keepdims=True)
        exp_shifted = np.exp(shifted)

        self.output = exp_shifted / exp_shifted.sum(
            axis=1,
            keepdims=True
        )

        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = self.output * (
            gradOutput
            - np.sum(
                gradOutput * self.output,
                axis=1,
                keepdims=True
            )
        )

        return self.gradInput

    def repr(self):
        return "SoftMax"


class LogSoftMax(Module):
    def init(self):
        super(LogSoftMax, self).init()

    def updateOutput(self, input):
        shifted = input - input.max(axis=1, keepdims=True)

        self.output = shifted - np.log(
            np.exp(shifted).sum(
                axis=1,
                keepdims=True
            )
        )

        return self.output

    def updateGradInput(self, input, gradOutput):
        probabilities = np.exp(self.output)

        self.gradInput = gradOutput - probabilities * np.sum(
            gradOutput,
            axis=1,
            keepdims=True
        )

        return self.gradInput

    def repr(self):
        return "LogSoftMax"


class BatchNormalization(Module):
    EPS = 1e-3

    def init(self, alpha=0.0):
        super(BatchNormalization, self).init()

        self.alpha = alpha
        self.moving_mean = None
        self.moving_variance = None

        self._mean = None
        self._variance = None
        self._normalized = None

    def updateOutput(self, input):
        if self.training:
            self._mean = np.mean(input, axis=0)
            self._variance = np.var(input, axis=0)

            if self.moving_mean is None:
                self.moving_mean = self._mean.copy()
                self.moving_variance = self._variance.copy()
            else:
                self.moving_mean = (
                    self.moving_mean * self.alpha
                    + self._mean * (1 - self.alpha)
                )

                self.moving_variance = (
                    self.moving_variance * self.alpha
                    + self._variance * (1 - self.alpha)
                )

            mean = self._mean
            variance = self._variance

        else:
            if self.moving_mean is None:
                mean = np.mean(input, axis=0)
                variance = np.var(input, axis=0)
            else:
                mean = self.moving_mean
                variance = self.moving_variance

            self._mean = mean
            self._variance = variance

        self._normalized = (
            (input - mean)
            / np.sqrt(variance + self.EPS)
        )

        self.output = self._normalized
        return self.output

    def updateGradInput(self, input, gradOutput):
        if self.training:
            n = input.shape[0]
            inverse_std = 1.0 / np.sqrt(
                self._variance + self.EPS
            )

            self.gradInput = (
                inverse_std / n
            ) * (
                n * gradOutput
                - np.sum(gradOutput, axis=0)
                - self._normalized
                * np.sum(
                    gradOutput * self._normalized,
                    axis=0
                )
            )
        else:
            self.gradInput = (
                gradOutput
                / np.sqrt(self._variance + self.EPS)
            )

        return self.gradInput

    def repr(self):
        return "BatchNormalization"


class Dropout(Module):
    def init(self, p=0.5):
        super(Dropout, self).init()

        if p < 0 or p >= 1:
            raise ValueError("p must satisfy 0 <= p < 1")

        self.p = p
        self.mask = None

    def updateOutput(self, input):
        if self.training:
            self.mask = (
                np.random.random_sample(input.shape) >= self.p
            ).astype(input.dtype)

            self.output = (
                input * self.mask / (1.0 - self.p)
            )
        else:
            self.mask = np.ones_like(input)
            self.output = input

        return self.output

    def updateGradInput(self, input, gradOutput):
        if self.training:
            self.gradInput = (
                gradOutput * self.mask / (1.0 - self.p)
            )
        else:
            self.gradInput = gradOutput

        return self.gradInput

    def repr(self):
        return "Dropout"


class ReLU(Module):
    def init(self):
        super(ReLU, self).init()

    def updateOutput(self, input):
        self.output = np.maximum(input, 0)
        return self.output

    def updateGradInput(self, input, gradOutput):
        self.gradInput = gradOutput * (input > 0)
        return self.gradInput

    def repr(self):
        return "ReLU"


class LeakyReLU(Module):
    def init(self, slope=0.03):
        super(LeakyReLU, self).init()
        self.slope = slope

    def updateOutput(self, input):
        self.output = np.where(
            input > 0,
            input,
            self.slope * input
        )

        return self.output

    def updateGradInput(self, input, gradOutput):
        derivative = np.where(
            input > 0,
            1.0,
            self.slope
        )

        self.gradInput = gradOutput * derivative
        return self.gradInput

    def repr(self):
        return "LeakyReLU"


class Conv2d(Module):
    """
    Двумерная свёртка.

    Формат входа:
        batch_size x channels x height x width

    Формат весов:
        out_channels x in_channels x kernel_height x kernel_width
    """

    def init(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0
    ):
        super(Conv2d, self).init()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)

        if isinstance(stride, int):
            stride = (stride, stride)

        if isinstance(padding, int):
            padding = (padding, padding)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding

        kernel_height, kernel_width = kernel_size

        stdv = 1.0 / np.sqrt(
            in_channels * kernel_height * kernel_width
        )

        self.W = np.random.uniform(
            -stdv,
            stdv,
            size=(
                out_channels,
                in_channels,
                kernel_height,
                kernel_width
            )
        )

        self.b = np.random.uniform(
            -stdv,
            stdv,
            size=out_channels
        )

        self.gradW = np.zeros_like(self.W)
        self.gradb = np.zeros_like(self.b)

    def updateOutput(self, input):
        batch, channels, height, width = input.shape

        if channels != self.in_channels:
            raise ValueError(
                "Количество каналов входа не совпадает с Conv2d"
            )

        kernel_height, kernel_width = self.W.shape[2:]
        stride_height, stride_width = self.stride
        padding_height, padding_width = self.padding

        padded = np.pad(
            input,
            (
                (0, 0),
                (0, 0),
                (padding_height, padding_height),
                (padding_width, padding_width)
            )
        )

        output_height = (
            height
            + 2 * padding_height
            - kernel_height
        ) // stride_height + 1

        output_width = (
            width
            + 2 * padding_width
            - kernel_width
        ) // stride_width + 1

        self._padded = padded

        self.output = np.empty(
            (
                batch,
                self.out_channels,
                output_height,
                output_width
            ),
            dtype=input.dtype
        )

        for i in range(output_height):
            for j in range(output_width):
                window = padded[
                    :,
                    :,
                    i * stride_height:i * stride_height + kernel_height,
                    j * stride_width:j * stride_width + kernel_width
                ]

                self.output[:, :, i, j] = (
                    np.einsum(
                        "nchw,ochw->no",
                        window,
                        self.W
                    )
                    + self.b
                )

        return self.output

    def updateGradInput(self, input, gradOutput):
        batch, channels, height, width = input.shape

        kernel_height, kernel_width = self.W.shape[2:]
        stride_height, stride_width = self.stride
        padding_height, padding_width = self.padding

        grad_padded = np.zeros_like(self._padded)

        output_height, output_width = gradOutput.shape[2:]

        for i in range(output_height):
            for j in range(output_width):
                start_height = i * stride_height
                start_width = j * stride_width

                grad_padded[
                    :,
                    :,
                    start_height:start_height + kernel_height,
                    start_width:start_width + kernel_width
                ] += np.einsum(
                    "no,ochw->nchw",
                    gradOutput[:, :, i, j],
                    self.W
                )

        if padding_height == 0 and padding_width == 0:
            self.gradInput = grad_padded
        else:
            self.gradInput = grad_padded[
                :,
                :,
                padding_height:padding_height + height,
                padding_width:padding_width + width
            ]

        return self.gradInput

    def accGradParameters(self, input, gradOutput):
        kernel_height, kernel_width = self.W.shape[2:]
        stride_height, stride_width = self.stride
        padding_height, padding_width = self.padding

        padded = np.pad(
            input,
            (
                (0, 0),
                (0, 0),
                (padding_height, padding_height),
                (padding_width, padding_width)
            )
        )

        output_height, output_width = gradOutput.shape[2:]

        for i in range(output_height):
            for j in range(output_width):
                window = padded[
                    :,
                    :,
                    i * stride_height:i * stride_height + kernel_height,
                    j * stride_width:j * stride_width + kernel_width
                ]

                self.gradW += np.einsum(
                    "no,nchw->ochw",
                    gradOutput[:, :, i, j],
                    window
                )

        self.gradb += gradOutput.sum(axis=(0, 2, 3))

    def zeroGradParameters(self):
        self.gradW.fill(0)
        self.gradb.fill(0)

    def getParameters(self):
        return [self.W, self.b]

    def getGradParameters(self):
        return [self.gradW, self.gradb]

    def repr(self):
        return (
            "Conv2d %d -> %d, kernel=%s, stride=%s, padding=%s"
            % (
                self.in_channels,
                self.out_channels,
                self.W.shape[2:],
                self.stride,
                self.padding
            )
        )


class MaxPool2d(Module):
    def init(self, kernel_size=2, stride=None, padding=0):
        super(MaxPool2d, self).init()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)

        if stride is None:
            stride = kernel_size

        if isinstance(stride, int):
            stride = (stride, stride)

        if isinstance(padding, int):
            padding = (padding, padding)

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def updateOutput(self, input):
        batch, channels, height, width = input.shape

        kernel_height, kernel_width = self.kernel_size
        stride_height, stride_width = self.stride
        padding_height, padding_width = self.padding

        padded = np.pad(
            input,
            (
                (0, 0),
                (0, 0),
                (padding_height, padding_height),
                (padding_width, padding_width)
            ),
            mode="constant",
            constant_values=-np.inf
        )

        output_height = (
            height
            + 2 * padding_height
            - kernel_height
        ) // stride_height + 1

        output_width = (
            width
            + 2 * padding_width
            - kernel_width
        ) // stride_width + 1

        self._padded_pool = padded

        self._argmax = np.empty(
            (
                batch,
                channels,
                output_height,
                output_width
            ),
            dtype=np.int64
        )

        self.output = np.empty(
            (
                batch,
                channels,
                output_height,
                output_width
            ),
            dtype=input.dtype
        )

        for i in range(output_height):
            for j in range(output_width):
                window = padded[
                    :,
                    :,
                    i * stride_height:i * stride_height + kernel_height,
                    j * stride_width:j * stride_width + kernel_width
                ]

                flat_window = window.reshape(
                    batch,
                    channels,
                    -1
                )

                self._argmax[:, :, i, j] = (
                    flat_window.argmax(axis=2)
                )

                self.output[:, :, i, j] = (
                    flat_window.max(axis=2)
                )

        return self.output

    def updateGradInput(self, input, gradOutput):
        batch, channels, height, width = input.shape

        kernel_height, kernel_width = self.kernel_size
        stride_height, stride_width = self.stride
        padding_height, padding_width = self.padding

        grad_padded = np.zeros_like(self._padded_pool)

        output_height, output_width = gradOutput.shape[2:]

        for i in range(output_height):
            for j in range(output_width):
                for n in range(batch):
                    for c in range(channels):
                        index = self._argmax[n, c, i, j]

                        delta_height, delta_width = divmod(
                            index,
                            kernel_width
                        )

                        grad_padded[
                            n,
                            c,
                            i * stride_height + delta_height,
                            j * stride_width + delta_width
                        ] += gradOutput[n, c, i, j]

        if padding_height == 0 and padding_width == 0:
            self.gradInput = grad_padded
        else:
            self.gradInput = grad_padded[
                :,
                :,
                padding_height:padding_height + height,
                padding_width:padding_width + width
            ]

        return self.gradInput

    def repr(self):
        return (
            "MaxPool2d kernel=%s, stride=%s, padding=%s"
            % (
                self.kernel_size,
                self.stride,
                self.padding
            )
        )


if __name__ == "__main__":
    np.random.seed(42)

    print("Лабораторная работа")
    print("Conv2d -> LeakyReLU -> MaxPool2d")
    print()

    x = np.random.randn(2, 1, 6, 6)

    conv = Conv2d()
    conv.init(
        in_channels=1,
        out_channels=2,
        kernel_size=3,
        padding=1
    )

    activation = LeakyReLU()
    activation.init(slope=0.03)

    pooling = MaxPool2d()
    pooling.init(
        kernel_size=2,
        stride=2
    )

    conv_output = conv.forward(x)
    activation_output = activation.forward(conv_output)
    output = pooling.forward(activation_output)

    print("Вход Conv2d:", x.shape)
    print("Выход Conv2d:", conv_output.shape)
    print("Выход LeakyReLU:", activation_output.shape)
    print("Выход MaxPool2d:", output.shape)

    print()
    print("Значения выхода MaxPool2d:")
    print(output)

    grad_output = np.ones_like(output)

    grad_pool = pooling.backward(
        activation_output,
        grad_output
    )

    grad_activation = activation.backward(
        conv_output,
        grad_pool
    )

    grad_input = conv.backward(
        x,
        grad_activation
    )

    print()
    print("Градиент по входу:", grad_input.shape)

    try:
        import torch

        torch_conv = torch.nn.Conv2d(
            in_channels=1,
            out_channels=2,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True
        )

        with torch.no_grad():
            torch_conv.weight.copy_(
                torch.tensor(
                    conv.W,
                    dtype=torch.float32
                )
            )

            torch_conv.bias.copy_(
                torch.tensor(
                    conv.b,
                    dtype=torch.float32
                )
            )

        torch_output = torch_conv(
            torch.tensor(
                x,
                dtype=torch.float32
            )
        ).detach().numpy()

        error = np.max(
            np.abs(
                conv_output.astype(np.float32)
                - torch_output
            )
        )

        print()
        print(
            "Максимальная ошибка Conv2d "
            "относительно PyTorch:",
            error
        )

    except ImportError:
        print()
        print(
            "PyTorch не установлен. "
            "Сравнение пропущено."
        )

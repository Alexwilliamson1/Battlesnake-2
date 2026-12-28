import torch
import torch.nn as nn
import torch.nn.functional as F

#The following is a class for creating a convolutional network.  The class takes the number of channels in the state observation and the board size as input and returns three Q-values and a state value:
class ConvolutionalNeuralNetwork(nn.Module):
    def __init__(self, input_channels=10, board_size=11):
        super().__init__()
        self.board_size = board_size
        #Using 6 convolutional layers to extract features from the input observations:
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True)
        )
        #A fully connected layer:
        self.shared = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * board_size * board_size, 512), 
            nn.ReLU(inplace=True)
        )
        #To compute an advantage value for each of the three actions:
        self.advantage_head = nn.Linear(512, 3)
        #To compute the estimated value of the current state:
        self.value_head = nn.Linear(512, 1)

        self._initialize_weights()

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(
                    module.weight,
                    nonlinearity="relu"
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        #Initializing the output layers of the network with small weights and biases to reduce the value of the initial outputs:
        nn.init.uniform_(self.advantage_head.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.advantage_head.bias, -3e-3, 3e-3)

        nn.init.uniform_(self.value_head.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.value_head.bias, -3e-3, 3e-3)

    def forward(self, x):
        x = self.features(x)
        x = self.shared(x)
        #To compute the state value and three advantage values:
        a = self.advantage_head(x)
        v = self.value_head(x)
        #Substituting the state and advantage values into the dueling network formula Q(s, a) = V(s) + A(s, a) - mean(A(s, ·)):
        q = v + (a - a.mean(dim=1, keepdim=True))
        #Returning 3 Q-values and the estimated state value:
        return q, v

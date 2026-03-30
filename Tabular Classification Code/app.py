import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import gradio as gr

# load dataset for scaling
data_df = pd.read_csv("riceClassification.csv")
data_df.dropna(inplace=True)
data_df.drop(['id'], axis=1, inplace=True)

original_df = data_df.copy()
max_values = original_df.abs().max()

# model class
class RiceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(7, 16)   # 7 features, 16 hidden neurons
        self.relu = nn.ReLU()
        self.linear = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.input_layer(x)
        x = self.relu(x)
        x = self.linear(x)
        x = self.sigmoid(x)
        return x

model = RiceModel()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()


def predict(*inputs):
    arr = np.array(inputs) / max_values[:-1].values
    arr = torch.tensor(arr, dtype=torch.float32)

    with torch.no_grad():
        output = model(arr)

    return float(output)


iface = gr.Interface(
    fn=predict,
    inputs=[gr.Number() for _ in range(7)],
    outputs="number",
    title="Rice Classification"
)

import os

if __name__ == "__main__":
    iface.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )
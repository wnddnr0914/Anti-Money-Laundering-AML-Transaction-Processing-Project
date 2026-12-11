"""Keep FraudGT's attention unchanged; expose its messages to PyG explainers."""
from torch_geometric.nn import MessagePassing


class ExplainableMessageSum(MessagePassing):
    def __init__(self):
        super().__init__(aggr='add', node_dim=0)
        self.fixed_edges = []

    def forward(self, edge_index, edge_messages, num_nodes):
        # Messages are [E, H, D]. PyG's explanation hook multiplies by
        # sigmoid(edge_mask) before aggregation, across every head/channel.
        return self.propagate(edge_index, edge_messages=edge_messages,
                              size=(num_nodes, num_nodes))

    def message(self, edge_messages):
        return edge_messages

    def explain_message(self, inputs, dim_size):
        messages = super().explain_message(inputs, dim_size)
        if self.fixed_edges:
            messages[self.fixed_edges] = inputs[self.fixed_edges]
        return messages


class ExplainableAttentionSum(ExplainableMessageSum):
    """Mask attention and normalize it over the remaining incoming edges."""

    def forward(self, edge_index, weighted_values, attention, num_nodes):
        import torch

        packed = torch.cat((weighted_values, attention), dim=-1)
        sums = super().forward(edge_index, packed, num_nodes)
        denominator = sums[..., -1:]
        return sums[..., :-1] / denominator.clamp_min(torch.finfo(sums.dtype).tiny)

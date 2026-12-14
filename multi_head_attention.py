import torch


def multi_head_attention():
    # inputs (a batch containing 1 input sequence)
    inputs = torch.tensor([
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],  # the
            [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],  # cat
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # sleeps
        ],
    ])  # 1 * 3 * 6 , 1 matrix of size 3*6
    b, num_tokens, d_in = inputs.shape
    # b is the batch size, here we have a batch containing only 1 input sequence
    # d_in is the dimension of the input token
    d_out = 6  # dimension of the context vector, generally for GPT models d_in and
    # d_out are equal
    num_heads = 2  # num of heads, GPT-3 model has 96 attention heads in each
    # transformer layer

    torch.manual_seed(123)
    # initialize trainable weight matrices, the size of these matrices will be d_in *
    # d_out
    w_query = torch.nn.Linear(d_in, d_out, bias=False)
    w_key = torch.nn.Linear(d_in, d_out, bias=False)
    w_value = torch.nn.Linear(d_in, d_out, bias=False)

    print("W_query: ", w_query.weight)  # matrix of size 6*6
    print("W_key: ", w_key.weight)  # matrix of size 6*6
    print("W_value: ", w_value.weight)  # matrix of size 6*6

    queries = w_query(inputs)  # inputs @ w_query([1*3*6] @ [6*6] = [1*3*6])
    keys = w_key(inputs)  # inputs @ w_key([1*3*6] @ [6*6] = [1*3*6])
    values = w_value(inputs)  # inputs @ w_value([1*3*6] @ [6*6] = [1*3*6])

    print("queries: \n", queries)  # 1 * 3 * 6 , 1 matrix of size 3*6
    print("keys: \n", keys)  # 1 * 3 * 6 , 1 matrix of size 3*6
    print("values: \n", values)  # 1 * 3 * 6 , 1 matrix of size 3*6

    # we implicitly split the matrix by adding a `num_heads` dimension
    # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
    # head_dim = d_out//num_heads
    head_dim = d_out // num_heads  # // is floor division: it divides, then drops the
    # fractional part
    queries = queries.view(b, num_tokens, num_heads, head_dim)  # (1*3*2*3)
    keys = keys.view(b, num_tokens, num_heads, head_dim)  # (1*3*2*3)
    values = values.view(b, num_tokens, num_heads, head_dim)  # (1*3*2*3)

    print("Reshaped queries matrix: \n", queries)
    print("Reshaped keys matrix: \n", keys)
    print("Reshaped values matrix: \n", values)

    # (1, 3, 2, 3)
    #  │  │  │  └─ 3 head_dim, head dimension
    #  │  │  └──── 2 num_heads, number of heads
    #  │  └─────── 3 num_tokens, number of tokens in the input sequence
    #  └────────── 1 batch size, number of input sequences in the batch
    #
    # Queries can be pictured like this:
    # Token 1
    #   Head 1: [-0.0756, -0.8178, -1.5658]
    #   Head 2: [ 4.2587,  0.0685,  3.3178]
    #
    # Token 2
    #   Head 1: [-1.6768, -4.0294, -4.5133]
    #   Head 2: [ 2.0778, -0.0338,  4.9064]
    #
    # Token 3
    #   Head 1: [-0.2503, -0.6925, -0.8684]
    #   Head 2: [ 0.9052,  0.0050,  1.1749]

    # Group matrices by number of heads
    # Transpose:
    # (b, num_tokens, num_heads, head_dim)
    #       |           |
    #       V           V
    # (b, num_heads, num_tokens, head_dim)
    #
    # To group by number of heads, switch the token and head axes.
    # Then each head contains the vectors for all 3 tokens.
    # Now Queries can be pictured like this:
    # Head 1 queries
    #   Token 1: [-0.0756, -0.8178, -1.5658]
    #   Token 2: [-1.6768, -4.0294, -4.5133]
    #   Token 3: [-0.2503, -0.6925, -0.8684]
    #
    # Head 2 queries
    #   Token 1: [4.2587,  0.0685, 3.3178]
    #   Token 2: [2.0778, -0.0338, 4.9064]
    #   Token 3: [0.9052,  0.0050, 1.1749]

    queries = queries.transpose(1, 2)
    keys = keys.transpose(1, 2)
    values = values.transpose(1, 2)

    print("Transposed queries matrix: \n", queries)
    print("Transposed keys matrix: \n", keys)
    print("Transposed values matrix: \n", values)

    # attn_scores =  queries @ keys.Transpose(2,3)
    print("Queries matrix: \n", queries)
    print("Keys.transpose(2,3): \n", keys.transpose(2, 3))

    attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head
    print("attn_scores: \n", attn_scores)

    mask = torch.triu(torch.ones([num_tokens, num_tokens]), diagonal=1)
    print("mask: \n", mask)
    attn_scores.masked_fill_(mask.bool(), -torch.inf)
    print("attn_scores: \n", attn_scores)
    attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
    print("attn_weights: \n", attn_weights)

    context_vec = (attn_weights @ values).transpose(1, 2)
    context_vec = context_vec.contiguous().view(b, num_tokens, d_out)
    print("Context vectors: \n", context_vec)

if __name__ == "__main__":
    multi_head_attention()

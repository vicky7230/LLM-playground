import torch


def main():
    out = torch.nn.Linear(3,3)
    print(out.weight)
if __name__ == '__main__':
        main()
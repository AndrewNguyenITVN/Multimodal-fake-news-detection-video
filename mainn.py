import argparse
import os
import random
import warnings
import numpy as np
import torch
from runn import Run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='fakesv', help='fakesv/fakett')
    parser.add_argument('--mode', default='train', help='train/inference_test')
    parser.add_argument('--epoches', type=int, default=30)
    parser.add_argument('--batch_size', type = int, default=128)
    parser.add_argument('--early_stop', type=int, default=5)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--gpu', default='0', type=str)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--alpha',type=float, default=0.7)
    parser.add_argument('--beta',type=float, default=0.1)
    parser.add_argument('--gamma',type=float, default=1.0)
    parser.add_argument('--inference_ckp', default='', help='input path of inference checkpoint when mode is inference_test')
    parser.add_argument('--path_ckp', default= './checkpoints/', type=str)
    parser.add_argument('--path_tb', default= './tensorboard/', type=str)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['CUDA_LAUNCH_BLOCKING']='1'
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    print (args)

    # Use cuda if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config={
        'dataset':args.dataset,
        'mode':args.mode,
        'epoches':args.epoches,
        'batch_size':args.batch_size,
        'early_stop':args.early_stop,
        'device':device,
        'lr':args.lr,
        'alpha':args.alpha,
        'beta':args.beta,
        'inference_ckp':args.inference_ckp,
        'path_ckp':args.path_ckp,
        'path_tb':args.path_tb,
        'gamma':args.gamma
    }
    
    run=Run(config)
    run.main()


if __name__ == '__main__':
    main()

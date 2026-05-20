from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_PEMS, Dataset_Solar, \
    Dataset_Pred
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'solar': Dataset_Solar,
    'pems': Dataset_PEMS,
}


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    train_only = args.train_only

    if flag == 'test' or flag == 'ar_test':
        shuffle_flag = False
        drop_last = False
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        freq = args.freq

    size = [args.ar_seq_len, args.label_len, args.ar_pred_len] if flag == 'ar_test' else [args.seq_len,
                                                                                          args.label_len,
                                                                                          args.pred_len]
    Data = data_dict[args.transfer_data if flag == 'ar_test' else args.data]
    batch_size = args.pretrain_batch_size if args.data == 'pretrain' and flag != 'ar_test' else args.batch_size
    data_set = Data(
        root_path=args.transfer_root_path if flag == 'ar_test' else args.root_path,
        data_path=args.transfer_data_path if flag == 'ar_test' else args.data_path,
        flag=flag,
        size=size,
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq,
        train_only=train_only
    )
    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader

    # data_set = Data(
    #     root_path=args.root_path,
    #     data_path=args.data_path,
    #     flag=flag,
    #     size=[args.seq_len, args.label_len, args.pred_len],
    #     features=args.features,
    #     target=args.target,
    #     timeenc=timeenc,
    #     freq=freq,
    #     train_only=train_only
    # )
    # print(flag, len(data_set))
    # data_loader = DataLoader(
    #     data_set,
    #     batch_size=batch_size,
    #     shuffle=shuffle_flag,
    #     num_workers=args.num_workers,
    #     drop_last=drop_last)
    # return data_set, data_loader

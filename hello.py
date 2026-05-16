#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2025/06/05 23:07:31
# @Author  : Kan HUANG (kan.huang@connect.ust.hk)
# @Desc    : None

import h5py
import numpy as np
import pandas as pd


def get_groups(h5_obj):
    """
    递归构建 HDF5 对象结构的嵌套字典。

    :param h5_obj: h5py.File 或 h5py.Group 对象
    :return: 表示 HDF5 对象结构的嵌套字典
    """
    result = {}
    for key in h5_obj.keys():
        obj = h5_obj[key]
        if isinstance(obj, h5py.Group):
            # 递归处理子组
            result[key] = get_groups(obj)
        else:
            # 数据集用 None 表示
            result[key] = None
    return result


def main():
    feature_name = "demo_feature"
    # 示例数据
    timestamp = pd.Series(pd.date_range("2025-01-01", periods=5))
    value = pd.Series([1, 2, 3, 4, 5])
    unit = pd.Series(["A", "B", "C", "D", "E"])
    t_pred = pd.DatetimeIndex(pd.date_range("2025-01-06", periods=5))
    y_pred_interp = np.random.rand(5)

    origin = {
        "timestamp": timestamp,
        "value": value,
        "unit": unit,
    }
    df_origin = pd.DataFrame(origin)
    pred = {
        "t_pred": t_pred,
        "y_pred_interp": y_pred_interp,
    }
    df_pred = pd.DataFrame(pred)

    df_origin.to_hdf("sample.h5", key=f"/{feature_name}/df_origin", format="table")
    df_pred.to_hdf("sample.h5", key=f"/{feature_name}/df_pred", format="table")

    # 重新打开文件以获取 HDF5 结构字典
    with h5py.File("sample.h5", "r") as f:
        h5_structure = get_groups(f)
        print("HDF5 文件结构字典:")
        print(h5_structure)

    # 读取 HDF5 文件，显式指定 engine='tables'
    df_origin = pd.read_hdf("sample.h5", key=f"/{feature_name}/df_origin")
    print("原始数据:")
    print(df_origin)
    print(df_origin.columns)
    for column in df_origin.columns:
        print(column)
        print(type(df_origin[column]))


if __name__ == "__main__":
    main()

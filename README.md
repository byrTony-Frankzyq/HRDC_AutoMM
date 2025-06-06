## 说明
实验的主要部分


### step 1
- 准备数据和数据的绝对路径，生成增广数据
- `argumented_data.py`里面`base_data_csv`


### step 2
- 在timm中选择自己想探索的模型。加入`list_search.py`的`model_to_explore`
- 方便查看自己版本timm支持的模型，可以使用`show_timm_models.py`
- 选择想使用的数据`TRAIN_CSV_PATH`
  
### step 3
- 将AutoGluon得到的调用方法记录在`path.json`中
- 使用`seq_test.py`



## AutoGluon相关说明
- AutoMM的使用说明
  - [简单调用](https://auto.gluon.ai/stable/tutorials/multimodal/multimodal_prediction/beginner_multimodal.html)
  - [调参](https://auto.gluon.ai/stable/tutorials/multimodal/advanced_topics/customization.html)
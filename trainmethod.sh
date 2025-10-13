#!/usr/bin/env bash
echo "当前 PATH: $PATH"
echo "开始测试......"
#python styleadv_train_few_shot_.py --path ablation/pairnum --sample_num_per_class 5 --weight_attack 0.2 --alpha 6 --beta 11  --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 0 --beta 0 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha -6 --beta -6 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 6 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 11 --beta 11 --ratio 4  --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 16 --beta 16 --ratio 4  --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 21 --beta 21  --ratio 4  --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 11 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 11 --beta 6 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 0 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/attackparam --sample_num_per_class 5 --sample_pair_num 3 --alpha 0 --beta 6 --ratio 4 --episode 6000
#wait
#2
#python styleadv_train_few_shot_.py --path ablation/pairnum --sample_num_per_class 5 --alpha 6 --beta 11 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/pairnum --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 11 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/pairnum --sample_num_per_class 5 --sample_pair_num 5 --alpha 6 --beta 11 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/pairnum --sample_num_per_class 5 --sample_pair_num 8 --alpha 6 --beta 11 --ratio 4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/pairnum --sample_num_per_class 5 --sample_pair_num 10 --alpha 6 --beta 11 --ratio 4 --episode 6000
#wait
#3
#python Qmatrixmethod.py --path ablation/lossweight --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 0 --ratio 4 --weight_kl 0.0 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/lossweight --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta -6 --ratio 4 --weight_kl 0.2 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/lossweight --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 6 --ratio 4  --weight_kl 0.4 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/lossweight --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 11 --ratio 4  --weight_kl 0.6 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/lossweight --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 16 --ratio 4  --weight_kl 0.8 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/lossweight --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 16 --ratio 4  --weight_kl 1.0 --episode 6000
#wait
#python Qmatrixmethod.py --path ablation/lossweight --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 16 --ratio 4  --weight_kl 1.2 --episode 6000
#wait
#4
#python styleadv_train_few_shot_.py --path ablation/baseline --sample_num_per_class 5 --alpha 0 --beta 0 --episode 6000
#wait
python Qmatrixmethod.py --path attackmethod/kl01 --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 11 --ratio 4  --weight_kl 0.1 --episode 6000
python Qmatrixmethod.py --path attackmethod/kl05 --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 11 --ratio 4  --weight_kl 0.5 --episode 6000
python Qmatrixmethod.py --path attackmethod/kl2 --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 11 --ratio 4  --weight_kl 2 --episode 6000
python Qmatrixmethod.py --path attackmethod/kl10 --sample_num_per_class 5 --sample_pair_num 3 --alpha 6 --beta 11 --ratio 4  --weight_kl 10 --episode 6000
echo "结束测试......."
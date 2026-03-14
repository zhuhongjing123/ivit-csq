import torch
from utils import *
import time
import torch.optim as optim
import os
import numpy as np
from models.model_vit import VisionTransformer
from models.model_ivit import IVisionTransformer
from utils.vit_configs import VIT_CONFIGS


def get_config():
	config = {
		"dataset": "cifar10",
		# "dataset": "cifar10-1",
		# "dataset": "cifar10-2",

		# "dataset": "coco",
		# "dataset": "nuswide_21",
		# "dataset": "imagenet",

		# "net": IVisionTransformer, "net_print": "I-ViT-B_32", "model_type": "I-ViT-B_32",
		# "pretrained_dir": r"F:\pretrainedVIT\ViT-B_32.npz",

		"net": VisionTransformer, "net_print": "ViT-B_32", "model_type": "ViT-B_32",
		"pretrained_dir": "pretrainedVIT/ViT-B_16.npz",

		"optimizer": {"type": optim.Adam, "optim_params": {"lr": 1e-5}},
		"device": torch.device("cuda"),
		"save_path": "Checkpoints_Results",

		"bit_list": [16],
		"epoch": 150,
		"test_map": 30,
		"batch_size": 32,
		"resize_size": 256,
		"crop_size": 224,
		"info": "CSQ",
		"lambda": 0.0001,
	}
	config = config_dataset(config)
	return config


def train_val(config, bit):
	Best_mAP = 0
	hash_bit = bit
	start_epoch = 1
	device = config["device"]
	train_loader, test_loader, dataset_loader, num_train, num_test, num_dataset = get_data(config)
	config["num_train"] = num_train  # len(dsets["train_set"])

	if "I-ViT" in config["net_print"]:
		vit_config = VIT_CONFIGS[config["model_type"]]
		net = IVisionTransformer(
			config=vit_config,
			img_size=config["crop_size"],
			num_classes=config["n_class"],
			hash_bit=hash_bit,
			use_cls_only=False
		).to(device)
	elif "ViT" in config["net_print"]:
		vit_config = VIT_CONFIGS[config["model_type"]]
		net = config["net"](
			config=vit_config,
			img_size=config["crop_size"],
			num_classes=config["n_class"],
			hash_bit=hash_bit,
			use_cls_only=False
		).to(device)
	else:
		net = config["net"](bit).to(device)
	print(f"Parameters: {sum(layer.numel() for layer in net.parameters()):,}")
	####################################################################################################################

	if not os.path.exists(config["save_path"]):
		os.makedirs(config["save_path"])

	best_path = os.path.join(config["save_path"], config["dataset"] + "_" + config["info"] + "_"
							 + config["net_print"] + "_Bit" + str(bit) + "-BestModel.pt")
	trained_path = os.path.join(config["save_path"], config["dataset"] + "_" + config["info"] + "_"
								+ config["net_print"] + "_Bit" + str(bit) + "-IntermediateModel.pt")
	results_path = os.path.join(config["save_path"], config["dataset"] + "_" + config["info"] + "_"
								+ config["net_print"] + "_Bit" + str(bit) + ".txt")
	f = open(results_path, 'a')

	if os.path.exists(trained_path):
		print('==> Resuming from checkpoint..')
		# checkpoint = torch.load(trained_path)
		checkpoint = torch.load(trained_path, weights_only=False)
		net.load_state_dict(checkpoint['net'])
		Best_mAP = checkpoint['Best_mAP']
		start_epoch = checkpoint['epoch'] + 1
	else:
		if "ViT" in config["net_print"]:
			print('==> Loading from pretrained model..')
			np.load(config['pretrained_dir'], allow_pickle=True)
	####################################################################################################################

	optimizer = config["optimizer"]["type"](net.parameters(), **(config["optimizer"]["optim_params"]))
	criterion = CSQLoss(config, bit)

	def train_step():
		nonlocal image, label, ind, train_loss
		image = image.to(device)
		label = label.to(device)

		optimizer.zero_grad()
		u = net(image)
		loss = criterion(u, label.float(), ind, config)
		train_loss += loss.item()
		loss.backward()
		torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
		# total_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
		# if iteration % 48 == 0:
		# 	print(f"cut Gradient Norm: {total_norm.item():.3f}")
		optimizer.step()

	for epoch in range(start_epoch, config["epoch"] + 1):
		start_time = time.time()
		current_time = time.strftime('%H:%M:%S', time.localtime(time.time()))
		print("%s-%s[%2d/%2d][%s] bit:%d, dataset:%s, training....\n" % (
			config["info"], config["net_print"], epoch, config["epoch"], current_time, bit, config["dataset"]), end="")

		net.train()
		train_loss = 0
		iteration = 0

		for image, label, ind in train_loader:
			iteration += 1
			train_step()

		train_loss = train_loss / len(train_loader)
		end_time = time.time()
		epoch_time = end_time - start_time

		print("loss:%.3f | Time: %.2f s" % (train_loss, epoch_time))
		f.write('Train | Epoch: %d | Loss: %.3f | Time: %.2f s \n' % (epoch, train_loss, epoch_time))
	####################################################################################################################

	if (epoch) % config["test_map"] == 0:
		tst_binary, tst_label = compute_result(test_loader, net, device=device)
		trn_binary, trn_label = compute_result(dataset_loader, net, device=device)
		mAP = CalcTopMap(trn_binary.numpy(), tst_binary.numpy(), trn_label.numpy(), tst_label.numpy(), config["topK"])
		if mAP > Best_mAP:
			Best_mAP = mAP
			P, R = pr_curve(trn_binary.numpy(), tst_binary.numpy(), trn_label.numpy(), tst_label.numpy())
			print(f'Precision Recall Curve data:\n"DSH":[{P},{R}],')
			f.write('PR | Epoch %d | ' % (epoch))
			for PR in range(len(P)):
				f.write('%.5f %.5f ' % (P[PR], R[PR]))
			f.write('\n')
			print("Saving in ", config["save_path"])
			state = {'net': net.state_dict(), 'Best_mAP': Best_mAP, 'epoch': epoch}
			torch.save(state, best_path)
		print("%s epoch:%d, bit:%d, dataset:%s, MAP:%.3f, Best MAP: %.3f" % (
	        config["info"], epoch, bit, config["dataset"], mAP, Best_mAP))
		f.write('Test | Epoch %d | MAP: %.3f | Best MAP: %.3f\n' % (epoch, mAP, Best_mAP))
		print(config)
		state = {'net': net.state_dict(), 'Best_mAP': Best_mAP, 'epoch': epoch}
		torch.save(state, trained_path)
	f.close()


def inference(config, bit, image):
	device = config["device"]
	net = config["net"](VIT_CONFIGS[config["model_type"]], config["crop_size"], zero_head=True,
						num_calsses=config["n_class"], hash_bit=bit).to(device)
	checkpoint = torch.load(config["save_path"] + "/BestModel.pt")
	net.load_state_dict(checkpoint["net"])
	net.eval()

	with torch.no_grad():
		image = image.to(device)
		hash_code = net(image)
	return hash_code


if __name__ == "__main__":
	config = get_config()
	print(config)
	for bit in config["bit_list"]:
		train_val(config, bit)

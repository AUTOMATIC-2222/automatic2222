import gc
from typing import List

import torch

class Optimizer:
	
	available_vram: float = 0
	effective_budget: float = 0
	weight_index: float = 0
	
	device: List[str] = []
	device_id = -1
	
	props = None
	total_vram_gb = None
	
	def get_free_vram_gb (self) -> float:
		
		"""
		Возвращает РЕАЛЬНО свободную память в данный момент, а не общую.
		"""
		
		if self.device_id == -1:
			return 0.0
		
		torch.cuda.empty_cache ()
		gc.collect ()
		
		total_mem = torch.cuda.get_device_properties (self.device_id).total_memory
		allocated_mem = torch.cuda.memory_allocated (self.device_id)
		
		return (total_mem - allocated_mem) / (1024 ** 3)
	
	def available_ram (self):
		
		# Получаем реально доступную чистую память перед генерацией
		self.available_vram = self.get_free_vram_gb ()
		
		# Выбираем стратегию на основе (Доступная Память минус Нагрузка Фичей)
		self.effective_budget = self.available_vram - (self.weight_index * 0.8)
		
	def optimize (self, args):
		
		"""Automatically tunes ComfyUI memory and precision flags for any GPU/CPU."""
		
		self.available_ram ()
		
		# Reset all manual overrides first
		
		args.cpu = False
		args.force_fp16 = False
		args.force_fp32 = False
		args.fp16_unet = False
		args.fp32_unet = False
		args.fp16_vae = False
		args.fp32_vae = False
		args.highvram = False
		args.normalvram = False
		args.lowvram = False
		args.novram = False
		args.use_pytorch_cross_attention = True
		
		# 1. Pure CPU fallback (no CUDA and no Apple MPS)
		if not torch.cuda.is_available () and not (hasattr (torch.backends, "mps") and torch.backends.mps.is_available ()):
			
			args.cpu = True
			args.force_fp32 = True
			args.fp32_unet = True
			args.fp32_vae = True
			
			return
		
		# 2. Apple Silicon (MPS)
		if hasattr (torch.backends, "mps") and torch.backends.mps.is_available () and not torch.cuda.is_available ():
			
			args.normalvram = True
			args.force_fp16 = True
			
			return
		
		# 3. NVIDIA CUDA GPU — inspect VRAM capacity and compute capability
		self.props = torch.cuda.get_device_properties (0)
		self.total_vram_gb = self.props.total_memory / (1024 ** 3)
		
		# Old cards (Pascal GTX 10xx, Maxwell, etc. with compute capability < 7.0)
		# often have slow or buggy FP16 tensor cores, though FP16 still saves VRAM
		if self.props.major < 7:
			
			args.fp16_unet = True
			args.fp32_vae = True  # Prevents black images on GTX 1060/1070/1080
		
		else:
			
			args.force_fp16 = True
			args.fp16_unet = True
			args.fp16_vae = True
		
		# Select VRAM management strategy based on physical VRAM size
		
		# RTX 3090, RTX 4090, A5000, A6000, A100, H100
		if self.total_vram_gb >= 20.0:
			args.highvram = True
		
		# RTX 4000 (8GB), RTX 3060 (12GB), RTX 3070/4070, T4 (16GB)
		elif self.total_vram_gb >= 7.5:
			args.normalvram = True
		
		# Office / budget cards: GTX 1650 (4GB), RTX 3050 (4-6GB)
		elif self.total_vram_gb >= 3.8:
			args.lowvram = True
		
		# Ultra-low VRAM (< 4GB, e.g., GT 1030 2GB)
		else:
			args.novram = True
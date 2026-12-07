import gc
from typing import List

import torch

import comfy_ui.comfy.model_management as mm
from core import Core

class Optimizer:
	
	available_vram: float = 0
	effective_budget: float = 0
	weight_index: float = 0
	
	device: List[str] = []
	device_id = -1
	
	def __init__ (self, core: Core):
		
		self.core = core
		
		self.device = self.core.config['device'].split (':')
		
		if self.device[0] == 'cuda':
			
			if torch.cuda.is_available ():
				
				self.device_id = torch.cuda.current_device ()
				
				self.core.verbose (f'[GPU CHECK] CUDA found on device {self.device_id}')
			
			else:
				raise RuntimeError ('[GPU CHECK] CUDA is set but not available')
	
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
		
		self.core.verbose (f"[GPU CHECK] VRAM state: {mm.vram_state}, UNet dtype: {mm.unet_dtype ()}")
		self.core.verbose (f'[GPU CHECK] Доступно VRAM: {self.available_vram:.2f} GB. Индекс нагрузки: {self.weight_index}. Эффективный бюджет: {self.effective_budget:.2f} GB')
	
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
			
			self.core.verbose (f"[GPU CHECK] Mode: CPU-only (FP32)")
			
			return
		
		# 2. Apple Silicon (MPS)
		if hasattr (torch.backends, "mps") and torch.backends.mps.is_available () and not torch.cuda.is_available ():
			args.normalvram = True
			args.force_fp16 = True
			
			self.core.verbose (f"[GPU CHECK] Mode: Apple MPS (FP16, NormalVRAM)")
			
			return
		
		# 3. NVIDIA CUDA GPU — inspect VRAM capacity and compute capability
		props = torch.cuda.get_device_properties (0)
		total_vram_gb = props.total_memory / (1024 ** 3)
		
		# Old cards (Pascal GTX 10xx, Maxwell, etc. with compute capability < 7.0)
		# often have slow or buggy FP16 tensor cores, though FP16 still saves VRAM
		if props.major < 7:
			
			args.fp16_unet = True
			args.fp32_vae = True  # Prevents black images on GTX 1060/1070/1080
		
		else:
			
			args.force_fp16 = True
			args.fp16_unet = True
			args.fp16_vae = True
		
		# Select VRAM management strategy based on physical VRAM size
		if total_vram_gb >= 20.0:
			# RTX 3090, RTX 4090, A5000, A6000, A100, H100
			args.highvram = True
			vram_mode = "HIGH_VRAM"
		elif total_vram_gb >= 7.5:
		# RTX 4000 (8GB), RTX 3060 (12GB), RTX 3070/4070, T4 (16GB)
			args.normalvram = True
			vram_mode = "NORMAL_VRAM"
		elif total_vram_gb >= 3.8:
		# Office / budget cards: GTX 1650 (4GB), RTX 3050 (4-6GB)
			args.lowvram = True
			vram_mode = "LOW_VRAM"
		else:
			# Ultra-low VRAM (< 4GB, e.g., GT 1030 2GB)
			args.novram = True
			vram_mode = "NO_VRAM"
		
		self.core.verbose (f"[HardwareAutoConfig] GPU: {props.name} ({total_vram_gb:.1f} GB, CC {props.major}.{props.minor}) ")
		self.core.verbose (f"| Mode: {vram_mode} | FP16: {args.fp16_unet}")
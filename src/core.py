from contextlib import contextmanager
from datetime import datetime
import gc
import os
import random
import re
from typing import List

import torch

from modules.s3_client import S3Client

class Core:
	
	config: dict = {
		
		'device': 'cuda:0',
		'debug': 0,
		'verbose': False,
		'metadata': True,
		'results': 'base64',
		'cache_dir': '',
		'wildcards_path': '',
		'output_name': '%Y%m%d_%H%M%S_%f',
		'format': 'png',
		'downloader': {
			'huggingface': {'token': ''},
		},
		
	}
	
	s3_client: S3Client
	
	available_vram: float = 0
	effective_budget: float = 0
	weight_index: float = 0
	
	props = None
	total_vram_gb = 0
	
	device: List[str] = []
	
	def init (self, **config):
		
		for key, value in self.config.items ():
			self.config[key] = config.get (key, value)
		
		self.device = self.config['device'].split (':')
		
		if len (self.device) == 1:
			self.device.append (str (0))
		
		if torch.cuda.is_available () or (hasattr (torch.backends, "mps") and torch.backends.mps.is_available ()):
			
			# NVIDIA CUDA GPU — inspect VRAM capacity and compute capability
			self.props = torch.cuda.get_device_properties (self.device[1])
			self.total_vram_gb = self.props.total_memory / (1024 ** 3)
		
		# Получаем реально доступную чистую память перед генерацией
		self.available_vram = self.get_free_vram_gb ()
		
		# Выбираем стратегию на основе (Доступная Память минус Нагрузка Фичей)
		self.effective_budget = self.available_vram - (self.weight_index * 0.8)
		
		self.s3_client = S3Client (self.config['downloader']['s3'])
	
	def get_free_vram_gb (self) -> float:
		
		"""
		Возвращает РЕАЛЬНО свободную память в данный момент, а не общую.
		"""
		
		if not self.props:
			return 0.0
		
		torch.cuda.empty_cache ()
		gc.collect ()
		
		allocated_mem = torch.cuda.memory_allocated (self.device[1])
		
		return (self.props.total_memory - allocated_mem) / (1024 ** 3)
	
	def random_line (self, file: str) -> str:
		
		file = open (file, 'rb')
		
		text = []
		
		for line in file:
			text.append (line.strip ())
		
		file.close ()
		
		return text[random.randrange (0, len (text))].decode ('utf-8')
	
	def file_date_name (self) -> str:
		
		date = datetime.today ()
		
		pat = re.compile (r'%(.+?)')
		
		pos = 0
		
		name = self.config['output_name']
		
		while m := pat.search (name, pos):
			
			pos = m.start () + 1
			name = name.replace (m[0], date.strftime (m[0]))
		
		return name
	
	def progress (self, step: int, timestep: int, latents):
		print (step, timestep, latents[0][0][0][0])
	
	def verbose (self, mess: str):
		
		if self.config['verbose']:
			print (mess)
	
	# Civit:  10000 b - 10$ = 10000 b / 5 b = 2000 / 30 = 66 g/d
	# Runpod: 0.50$ * (15 / 60 / 60) = 0.002 = 4$
	
	def get_gen_price (self, hour_price, gen_time_sec):
		return hour_price * (gen_time_sec / 60 / 60)
	
@contextmanager
def suppress_stderr ():
	
	"""Temporarily redirects stderr (C++ errors) to the void."""
	
	# Open the system "black hole" (for Windows this is 'nul', for Linux/Mac - '/dev/null')
	null_fds = [os.open (os.devnull, os.O_WRONLY)]
	
	# Save the original stderr
	save_fds = [os.dup (2)]
	
	try:
		
		# Redirect stderr (handle 2) to null
		os.dup2 (null_fds[0], 2)
		yield
	
	finally:
		
		# Return everything back
		os.dup2 (save_fds[0], 2)
		
		os.close (null_fds[0])
		os.close (save_fds[0])
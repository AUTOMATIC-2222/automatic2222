from abc import ABC
import json
import os
import random
import re

from PIL import PngImagePlugin

from optimizer import Optimizer
from core import Core
from PIL.Image import Image
from downloader import Downloader
from modules.image import prepare_exif, get_image_bytes, base64_encode, get_bytes_sha256

class Workflow (ABC):
	
	core: Core
	
	data: dict = {}
	model: dict = {}
	switches: dict = {}
	
	pipe = None
	
	image_metadata: dict = {}
	
	downloader: Downloader
	
	def __init__ (self, core: Core):
		
		self.core = core
		
		self.downloader = Downloader (self.core.config['downloader'], self.core.s3_client)
		
	def init (self, data: dict):
		
		self.data.update (data)
		
	def save_image (self, image: Image) -> str:
		
		self.image_metadata['software'] = 'Custom Serverless Diffusers Engine'
		
		json_string = json.dumps (self.image_metadata, ensure_ascii = False, indent = 2)
		
		if self.core.config['format'] == 'png':
			
			if self.core.config['metadata']:
				
				png_info = PngImagePlugin.PngInfo ()
				
				png_info.add_text ('parameters', json_string)
				
			else:
				png_info = None
			
			bytes = get_image_bytes (image, 'PNG', pnginfo = png_info)
			
			if self.core.config['results'] == 's3':
				
				sha256 = get_bytes_sha256 (bytes)
				mime_type = f'image/{self.core.config['format'].lower ()}'
				
				output = self.core.s3_client.upload_bytes (bytes, 'results', f'{sha256}.{self.core.config['format']}', mime_type)
				
			else:
				output = base64_encode (bytes)
			
			return output
			
		elif self.core.config['format'] == 'jpg':
			
			bytes = get_image_bytes (image, 'JPEG', quality = 95, exif = prepare_exif (json_string))
			
			if self.core.config['results'] == 's3':
				
				sha256 = get_bytes_sha256 (bytes)
				mime_type = f'image/{self.core.config['format'].lower ()}'
				
				output = self.core.s3_client.upload_bytes (bytes, 'results', f'{sha256}.{self.core.config['format']}', mime_type)
				
			else:
				output = base64_encode (bytes)
			
			return output
			
		else:
			raise RuntimeError (f'Wrong format {self.core.config["format"]}')
	
	def generate_local_path (self, source: str, **kwargs):
		
		if not self.core.config['verbose']:
			kwargs['callback'] = None
		
		return self.downloader.generate_local_path (source, **kwargs)
	
	def model_kwargs (self) -> dict:
		
		model_kwargs = {
			
			'use_safetensors': True,
			'low_cpu_mem_usage': True,
			'token': self.core.config['downloader']['huggingface']['token'],
			
		}
		
		if 'cache_dir' in self.core.config and self.core.config['cache_dir']:
			model_kwargs['ov_config'] = { 'CACHE_DIR': self.core.config['cache_dir'], }
		
		return model_kwargs
	
	def get_prompts (self, prompt_file: str) -> str:
		
		self.core.verbose ('Reading prompts file: ' + prompt_file)
		
		file = open (prompt_file, 'rb')
		
		return file[0].strip ().decode ('utf-8')
	
	def process_prompt (self, prompt) -> str:
		
		# Wildcards
		
		pat = re.compile (r'__(.+?)__')
		
		pos = 0
		
		while m := pat.search (prompt, pos):
			
			pos = m.start () + 1
			
			file = os.path.abspath (os.path.join (self.core.config['wildcards_path'], m[1] + '.txt'))
			
			if os.path.exists (file):
				
				line = self.core.random_line (file)
				prompt = prompt.replace (m[0], line, 1)
			
			else:
				raise ValueError ('Wildcard file ' + file + ' not found')
		
		# OR clause
		
		pattern = re.compile (r'{(.+?)}')
		
		pos = 0
		
		while m := pattern.search (prompt, pos):
			
			pos = m.start () + 1
			
			text = str (m[1]).split ('|')
			
			line = text[random.randrange (0, len (text))]
			
			prompt = self.process_prompt (prompt.replace (m[0], line, 1))
		
		return prompt
import os
import sys

import runpod

sys.path.insert (0, os.path.abspath ('src/_comfy'))

import comfy.cli_args

sys.path.insert (0, '/app/site-packages')
sys.path.insert (0, '/app/src')

from _optimizer import Optimizer

optimizer = Optimizer ()

optimizer.optimize (comfy.cli_args.args)

from core import Core

import comfy.model_management as mm

# from jobs.image2caption import Image2Caption
from jobs.image2image import Image2Image
from jobs.image2pose import Image2Pose
from jobs.text2image import Text2Image

async def handler (data) -> dict:
	
	core = Core ()
	
	data = data['input']
	
	config = data['config']
	print (config)
	core.init (
		
		device = config['device'],
		verbose = config['verbose'],
		results = config.get ('results', core.config['results']),
		
		downloader = {
			
			'workspace_dir': config['downloader']['workspace_dir'],
			
			's3': {
				
				'endpoint': 'https://ca79ba62986500cb141e1fd11ca143fc.r2.cloudflarestorage.com',
				'access_key_id': '6002c3d1b14724871bfe6ec40cc779bd',
				'secret_access_key': 'cbf9d5efdfcfc9ce43d78b56c3f774f3271c9f7c7c698249dfa16bf734462abe',
				
			},
			
			'huggingface': { 'token': os.environ['HF_TOKEN'], },
			
		}
	
	)
	
	core.verbose (f'[GPU CHECK] VRAM state: {mm.vram_state}, UNet dtype: {mm.unet_dtype ()}')
	core.verbose (f'[GPU CHECK] Доступно VRAM: {optimizer.available_vram:.2f} GB. Индекс нагрузки: {optimizer.weight_index}. Эффективный бюджет: {optimizer.effective_budget:.2f} GB')
	
	if optimizer.props:
		core.verbose (f'[GPU CHECK] GPU: {optimizer.props.name} ({optimizer.total_vram_gb:.1f} GB, CC {optimizer.props.major}.{optimizer.props.minor})')
	
	jobs = {
		
		'text2image': Text2Image,
		'image2image': Image2Image,
		'image2pose': Image2Pose,
		# 'image2caption': Image2Caption,
		
	}
	
	workflows = data['workflows']
	
	if workflows:
		
		for workflow, tasks in workflows.items ():
			
			if workflow in jobs:
				
				if tasks:
					
					return {
						'status': 'success',
						'results': { workflow: await jobs[workflow] (core).process (tasks), },
					}
				
				else:
					
					return {
						'status': 'error',
						'message': f'Tasks not found for workflow {workflow}',
					}
				
			else:
				return { 'status': 'error', 'message': f'Workflow {workflow} not found', }
	
	return { 'status': 'error', 'message': 'Workflows not found', }
	
if __name__ == '__main__':
	runpod.serverless.start ({ 'handler': handler, })
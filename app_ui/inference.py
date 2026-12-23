"""Un pipeline local, deux adaptateurs résidents et un verrou pour toute la paire."""
import gc,threading,time,hashlib
from .data import CFG,ROOT,MODELS,archive

class Engine:
    def __init__(self):
        self.lock=threading.Lock()
        self.pipe=None
        self.layers=[]
    def load(self):
        if self.pipe is not None:return
        import torch
        from diffusers import StableDiffusionPipeline
        from peft.tuners.tuners_utils import BaseTunerLayer
        if not torch.cuda.is_available():raise RuntimeError('GPU CUDA indisponible. Vérifiez le pilote NVIDIA.')
        pipe=StableDiffusionPipeline.from_pretrained(str(ROOT/CFG['base_path']),variant='fp16',torch_dtype=torch.float16,
            use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True)
        for name in ['E1','E3']:
            p=ROOT/'models/lora'/name/'pytorch_lora_weights.safetensors'
            if name=='E1':
                p=ROOT/CFG['adapter_path']
                if hashlib.sha256(p.read_bytes()).hexdigest()!=CFG['adapter_sha256']:raise ValueError('Empreinte E1 incorrecte.')
            pipe.load_lora_weights(str(p.parent),weight_name=p.name,adapter_name=name,local_files_only=True)
        pipe.set_adapters(['E1','E3'],adapter_weights=[0.,0.])
        self.layers=[m for m in pipe.unet.modules() if isinstance(m,BaseTunerLayer)]
        if len(self.layers)!=128 or type(pipe.scheduler).__name__!=CFG['inference']['scheduler']:
            raise RuntimeError('Configuration du UNet ou du planificateur incompatible.')
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()
        pipe.set_progress_bar_config(disable=True)
        self.pipe=pipe
    def select(self,model,scale):
        if model not in MODELS or not 0<=scale<=1.5:raise ValueError('Modèle ou intensité invalide.')
        for m in self.layers:
            for name in ('E1','E3'):
                m.set_scale(name,scale if model==name else 0.)
    def render(self,jobs,progress):
        for job in jobs:
            if not job['prompt'].strip():raise ValueError('Décrivez le motif souhaité avant de lancer le rendu.')
            if job['model'] not in MODELS or not 0<=job['lora_scale']<=1.5:raise ValueError('Réglages invalides.')
        if not self.lock.acquire(blocking=False):raise RuntimeError('Une génération est en cours. Réessayez après sa fin.')
        try:
            import torch
            progress(0.,'Préparation du modèle local…')
            self.load()
            results=[]
            for j,job in enumerate(jobs):
                model=job['model']
                scale=job['lora_scale'] if model!='baseline' else 0.
                self.select(model,scale)
                args={k:job[k] for k in ['prompt','negative_prompt','guidance_scale','num_inference_steps']}
                generator=torch.Generator(device='cpu').manual_seed(job['seed'])
                def tick(pipe,i,t,kwargs):
                    total=len(pipe.scheduler.timesteps)
                    progress((j+.97*(i+1)/total)/len(jobs),f"{MODELS[model]} · Débruitage {i+1}/{total}")
                    return kwargs
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                with torch.inference_mode():
                    result=self.pipe(**args,width=512,height=512,num_images_per_prompt=1,generator=generator,callback_on_step_end=tick)
                torch.cuda.synchronize()
                duration=time.perf_counter()-start
                if result.nsfw_content_detected and result.nsfw_content_detected[0]:
                    raise ValueError('Image écartée par le filtre de sécurité. Reformulez votre demande.')
                results.append(archive(result.images[0],dict(job,lora_scale=scale,seconds=duration,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),width=512,height=512,
                    base_model=CFG['base_model'],revision=CFG['revision'],scheduler=type(self.pipe.scheduler).__name__,dtype='float16')))
            progress(1.,'Rendu terminé')
            return results
        except Exception as ex:
            if isinstance(ex,ValueError):raise
            self.layers=[]
            self.pipe=None
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            if isinstance(ex,torch.cuda.OutOfMemoryError) or 'out of memory' in str(ex).lower():
                raise RuntimeError('Mémoire GPU insuffisante. Fermez les autres applications GPU puis réessayez.') from ex
            raise RuntimeError(f'Échec du rendu local. Vérifiez CUDA et les poids sur D. {ex}') from ex
        finally:
            try:self.select('baseline',0.)
            finally:self.lock.release()

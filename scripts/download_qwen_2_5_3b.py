from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Qwen/Qwen2.5-3B-Instruct',
    local_dir=r'C:\Users\10084\Desktop\skill-guard_xin\instruction_focus_sam\models\qwen\Qwen2.5-3B-Instruct',
    local_dir_use_symlinks=False,
    resume_download=True,
)
print('DOWNLOAD_DONE')

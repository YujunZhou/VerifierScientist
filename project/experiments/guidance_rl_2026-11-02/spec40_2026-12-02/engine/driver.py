"""The project's actual veRL entry with its sampler-state fix, isolated from the old reward/optimizer."""
def main():
    import json,os
    import hydra
    import ray
    import torch
    from pathlib import Path
    from verl.trainer import main_ppo
    from verl.trainer.main_ppo import migrate_legacy_reward_impl
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.device import auto_set_device
    from guidance_rl.training import restore_epoch_boundary

    class RestoringTrainer(RayPPOTrainer):
        def _get_gen_batch(self, batch):
            if not self.config.trainer.val_only:
                schedule=json.loads(Path(os.environ['VS40_PROMPT_ORDER']).read_text())
                seen=[str(x['task_id']) for x in batch.non_tensor_batch['extra_info']]
                if seen!=schedule[str(self.global_steps)]:
                    raise RuntimeError(f'pre-generation task order differs at step {self.global_steps}')
            return super()._get_gen_batch(batch)

        def _load_checkpoint(self):
            super()._load_checkpoint()
            if self.config.trainer.resume_mode == "resume_path" and self.global_steps % len(self.train_dataloader) == 0:
                state = torch.load(Path(self.config.trainer.resume_from_path) / "data.pt",
                                   map_location="cpu", weights_only=False)
                restore_epoch_boundary(self.train_dataloader, state, self.global_steps)

    class Runner(main_ppo.TaskRunner):
        def run(self, config):
            from verl.trainer import main_ppo as entry
            entry.RayPPOTrainer = RestoringTrainer
            return super().run(config)

    @hydra.main(config_path=None, config_name=None, version_base=None)
    def enter(config):
        auto_set_device(config)
        main_ppo.run_ppo(migrate_legacy_reward_impl(config), task_runner_class=ray.remote(num_cpus=1)(Runner))

    enter()

if __name__ == "__main__":
    main()

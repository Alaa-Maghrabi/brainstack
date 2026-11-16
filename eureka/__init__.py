"""Eureka harness (PLAN.md 4.4, S0 W2): LLM-written rewards + proxy PPO on Isaac Lab.

Host-side modules (``cache``, ``llm``, ``prompts``, ``reward_code``, ``accounting``,
``harness``) are stdlib only. ``lift_state``, ``stats`` and ``isaac_reward_train`` run
inside brainstack-isaaclab (torch, Isaac Lab). See eureka/README.md.
"""

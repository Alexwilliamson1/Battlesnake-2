from Environment import VectorizedEnv
import multiprocessing as mp
import queue
import time
import random
import copy

#Hyperparameters:
gamma = 0.99
batch_size = 1024
num_steps = 750_000_000
target_update = round(1000 / (batch_size / 8))
opponent_update = round(5000 / (batch_size / 8))
snapshot_interval = 1_000_000
beta_start = 0.4
beta_anneal_steps = 750_000_000
max_opponents = 8
envs_per_process = 16

#Adjust the following based on the device used to run the program.  From testing, one can use 1-3 processes to run the program on a device with one CPU and 30 or more processes to run the program on a GPU, such as a NVIDIA RTX A4500.  The number of processes that one can use is primarily limited by the amount of RAM available on one's device. 
num_processes = 1

device = "cpu"

def main():

    global device

    from Network import ConvolutionalNeuralNetwork
    from ReplayBuffer import PrioritizedReplayBuffer
    import torch
    import torch.nn.functional as F
    import torch.optim as optim
    import numpy as np

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    optimizer_steps = 0
    training_steps = 0
    beta = 0.4
    #To create the policy and target networks:
    policy_net = ConvolutionalNeuralNetwork().to(device)
    target_net = ConvolutionalNeuralNetwork().to(device)

    #To create the optimizer and replay buffer:
    optimizer = optim.Adam(policy_net.parameters(), lr=1e-4)
    buffer = PrioritizedReplayBuffer()
    
    #To assign the state dictionaries and other data saved in checkpoint.pth to ConvolutionalNeuralNetwork objects and other variables:
    try:
        checkpoint = torch.load("checkpoint.pth", map_location=device)

    except FileNotFoundError:
        print("There is no checkpoint.pth file in the working directory.  Training will begin at step zero.")

        target_net.load_state_dict(policy_net.state_dict())
        latest_opponent = make_opponent_snapshot(policy_net)
        opponent_pool = []

    else:
        try:
            policy_net.load_state_dict(checkpoint['policy_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'target_state_dict' in checkpoint:
                target_net.load_state_dict(checkpoint['target_state_dict'])
            else:
                target_net.load_state_dict(policy_net.state_dict())
            if 'latest_opponent_state_dict' in checkpoint:
                latest_opponent = network_from_state_dict(checkpoint['latest_opponent_state_dict'])
            elif 'opponent_state_dict' in checkpoint:
                latest_opponent = network_from_state_dict(checkpoint['opponent_state_dict'])
            else:
                latest_opponent = make_opponent_snapshot(policy_net)
            saved_pool = checkpoint.get('opponent_pool', [])
            opponent_pool = [network_from_state_dict(state) for state in saved_pool]
            
            optimizer_steps = checkpoint.get('optimizer_steps', 0)
            training_steps = checkpoint.get('training_steps', 0)
            beta = checkpoint.get('beta', 0.4)

            del checkpoint
            del saved_pool

            import gc
            gc.collect()

            print("checkpoint.pth has succesfully loaded.")

        except Exception:
            raise RuntimeError(
                "There was a problem using the existing checkpoint.pth.  The program is stopping.")

    last_hour_time = time.monotonic()
    last_hour_steps = training_steps

    next_snapshot_step = ((training_steps // snapshot_interval) + 1) * snapshot_interval

    next_checkpoint_step = ((training_steps // 500_000) + 1) * 500_000

    next_print_step = ((training_steps // 100_000) + 1) * 100_000

    #To set the policy network to training mode and the target network to evaluation mode:
    policy_net.train()
    target_net.eval()

    opponent_networks = {}

    opponent_counter = 0

    latest_opponent_id = f"opponent_{opponent_counter}"

    opponent_networks[latest_opponent_id] = latest_opponent

    opponent_pool_ids = []

    for network in opponent_pool:
        opponent_counter += 1
        opponent_id = f"opponent_{opponent_counter}"

        opponent_networks[opponent_id] = network
        opponent_pool_ids.append(opponent_id)

    manager = mp.Manager()

    opponent_lock = manager.RLock()

    opponent_refcounts = manager.dict()

    for opponent_id in opponent_networks:
        opponent_refcounts[opponent_id] = 0

    opponent_catalogue = manager.dict({
        "latest_opponent_id": latest_opponent_id,
        "opponent_pool_ids": opponent_pool_ids
    })

    request_queue = mp.Queue()
    transition_queue = mp.Queue(maxsize=20)

    response_queues = [mp.Queue() for _ in range(num_processes)]

    workers = []

    for worker_id in range(num_processes):
        process = mp.Process(
            target=worker_process,
            args=(
                worker_id,
                request_queue,
                response_queues[worker_id],
                transition_queue,
                opponent_catalogue,
                opponent_refcounts,
                opponent_lock
            )
        )

        process.start()
        workers.append(process)

    #To create tensors from the training data; calculate Q-values, target values, TD errors, loss, and priorities; and step the optimizer:
    def train_step():
        #Accumulating 2000 experiences in the replay buffer before training the network:
        if len(buffer) < 2000:
            return False

        #Obtaining a sample of experiences from the replay buffer:
        batch, indices, weights = buffer.sample(batch_size, beta)

        states, actions, rewards, next_states, masks, masks_next, dones = zip(*batch)

        #Creating tensors from the experience data:
        states_tensor = torch.as_tensor(np.asarray(states, dtype=np.float32), device=device)

        actions_tensor = torch.as_tensor(np.asarray(actions, dtype=np.int64), device=device)

        rewards_tensor = torch.as_tensor(np.asarray(rewards, dtype=np.float32), device=device)

        next_states_tensor = torch.as_tensor(np.asarray(next_states, dtype=np.float32), device=device)

        masks_tensor = torch.as_tensor(np.asarray(masks, dtype=np.float32), device=device)

        masks_next_tensor = torch.as_tensor(np.asarray(masks_next, dtype=np.float32), device=device)

        dones_tensor = torch.as_tensor(np.asarray(dones, dtype=np.float32), device=device)

        weights_tensor = torch.as_tensor(weights, dtype=torch.float32, device=device)

        #Calculating Q-values for each state:
        q_values_all, _ = policy_net(states_tensor)
        q_values = q_values_all.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            #Using the policy network to calculate Q-values for the next states:
            next_q_policy, _ = policy_net(next_states_tensor)
            #Applying the masks for the next states:
            next_q_policy = next_q_policy.masked_fill(masks_next_tensor == 0, -1e9)
            #Finding the highest Q-value for each next state and returning its index:
            next_actions = next_q_policy.argmax(dim=1, keepdim=True)
            #Using the target network to calculate Q-values for the next states:
            next_q_target, next_v_target = target_net(next_states_tensor)
            #Applying the masks for the next states:
            next_q_target = next_q_target.masked_fill(masks_next_tensor == 0, -1e9)
            #Using the target network Q-values corresponding to the "next_actions" indices as the Q-values for the next states:
            next_q = next_q_target.gather(1, next_actions).squeeze(1)
            #Setting all Q-values for terminal states to zero:
            next_q = next_q * (1 - dones_tensor)
            #Calculating the target values by adding the rewards to the product of the Q-values for the next states and the discount factor:
            target = rewards_tensor + gamma * next_q
            
        #Calculating the temporal difference (TD) errors:
        td_errors = q_values - target
        #Calculating the average loss from the loss values for each sampled experience:
        q_loss_per_sample = F.smooth_l1_loss(q_values, target, reduction='none')
        q_loss = (weights_tensor * q_loss_per_sample).mean()
        loss = q_loss
        #Ensuring all loss values are finite:
        if not torch.isfinite(loss).item():
            print("Skipping a nonfinite loss:", loss.item())
            optimizer.zero_grad(set_to_none=True)
            return False
        optimizer.zero_grad(set_to_none=True)
        #Determining which network weights contribute to the loss through backpropogation:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
        #Updating the network weights:
        optimizer.step()
        #Creating new priority values for buffer sampling from the TD errors:
        new_priorities = td_errors.abs().detach().cpu().numpy() + 1e-6
        #Updating the current priority values:
        buffer.update_priorities(indices, new_priorities)
        return True

    pending_transitions = 0

    try:
        while training_steps < num_steps:
            policy_net.eval()

            process_inference_requests(
                request_queue,
                response_queues,
                opponent_networks,
                policy_net,
                device
            )

            policy_net.train()

            for _ in range(20):
                try:
                    transitions = transition_queue.get_nowait()

                except queue.Empty:
                    break

                for transition in transitions:
                    buffer.push(*transition)

                training_steps += len(transitions)
                pending_transitions += len(transitions)

            while pending_transitions >= batch_size:
                trained = train_step()

                if not trained:
                    break

                pending_transitions -= batch_size
                optimizer_steps += 1

                beta = min(1.0, beta_start + (1.0 - beta_start) * training_steps / beta_anneal_steps)

                if optimizer_steps % target_update == 0:
                    target_net.load_state_dict(policy_net.state_dict())

                    target_net.eval()

                previous_latest_id = opponent_catalogue["latest_opponent_id"]

                if optimizer_steps % opponent_update == 0:
                    opponent_counter += 1

                    new_opponent_id = f"opponent_{opponent_counter}"

                    opponent_networks[new_opponent_id] = (
                        make_opponent_snapshot(policy_net)
                    )

                    with opponent_lock:
                        opponent_refcounts[new_opponent_id] = 0

                        opponent_catalogue["latest_opponent_id"] = (new_opponent_id)

                if training_steps >= next_snapshot_step:
                    with opponent_lock:
                        pool_ids = list(opponent_catalogue["opponent_pool_ids"])

                        if previous_latest_id not in pool_ids:
                            pool_ids.append(previous_latest_id)

                        pool_ids = pool_ids[-max_opponents:]

                        opponent_catalogue["opponent_pool_ids"] = pool_ids

                    next_snapshot_step += snapshot_interval

                    cleanup_opponent_networks(
                        opponent_networks,
                        opponent_catalogue,
                        opponent_refcounts,
                        opponent_lock
                    )

                if optimizer_steps % 5_000 == 0:
                    print(f"Optimizer steps completed: {optimizer_steps}")
                    print(f"Beta = {beta}")

            if training_steps >= next_checkpoint_step:
                torch.save({
                    "policy_state_dict": policy_net.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "target_state_dict": target_net.state_dict(),
                    "latest_opponent_state_dict":
                        opponent_networks[
                            opponent_catalogue["latest_opponent_id"]
                        ].state_dict(),
                    "opponent_pool": [
                        opponent_networks[opponent_id].state_dict()
                        for opponent_id in opponent_catalogue["opponent_pool_ids"]
                    ],
                    "optimizer_steps": optimizer_steps,
                    "training_steps": training_steps,
                    "beta": beta,
                }, "checkpoint.pth")

                next_checkpoint_step += 500_000

            if training_steps >= next_print_step:
                print(f"Training steps completed: {training_steps}")

                next_print_step += 100_000

            current_time = time.monotonic()

            if current_time - last_hour_time >= 3600:
                steps_this_hour = training_steps - last_hour_steps

                print(
                    f"Training steps completed in the last hour: "
                    f"{steps_this_hour:,}"
                )

                print(
                    f"Average training steps per second: "
                    f"{steps_this_hour / (current_time - last_hour_time):,.2f}"
                )

                last_hour_steps = training_steps
                last_hour_time = current_time

    finally:
        #To terminate the processes:
        for process in workers:
            process.terminate()

        for process in workers:
            process.join()

        #To save the training data upon program termination:
        torch.save({
            "policy_state_dict": policy_net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "target_state_dict": target_net.state_dict(),
            "latest_opponent_state_dict":
                opponent_networks[
                    opponent_catalogue["latest_opponent_id"]
                ].state_dict(),
            "opponent_pool": [
                opponent_networks[opponent_id].state_dict()
                for opponent_id in opponent_catalogue["opponent_pool_ids"]
            ],
            "optimizer_steps": optimizer_steps,
            "training_steps": training_steps,
            "beta": beta,
        }, "checkpoint.pth")

class InferenceClient:
    def __init__(self, worker_id, request_queue, response_queue):
        self.worker_id = worker_id
        self.request_queue = request_queue
        self.response_queue = response_queue
        self.request_id = 0

    def _request(self, request_type, **kwargs):
        request_id = self.request_id
        self.request_id += 1

        self.request_queue.put({
            "worker_id": self.worker_id,
            "request_id": request_id,
            "type": request_type,
            **kwargs
        })

        while True:
            response = self.response_queue.get()

            if response["request_id"] == request_id:
                if "error" in response:
                    raise RuntimeError(response["error"])

                return response["result"]

    def select_actions(self, opponent_id, game_states):
        return self._request("actions", opponent_id=opponent_id, game_states=game_states)

    def evaluate_values(self, observations, masks):
        return self._request("values", observations=observations, masks=masks)

#A class for storing and choosing opponent policies:
class OpponentManager:
    def __init__(
        self,
        opponent_catalogue,
        opponent_refcounts,
        opponent_lock,
        historical_probability=0.10
    ):

        self.opponent_catalogue = opponent_catalogue
        self.opponent_refcounts = opponent_refcounts
        self.opponent_lock = opponent_lock
        self.historical_probability = historical_probability

    def choose_opponent_id(self, rng):
        with self.opponent_lock:
            latest_id = self.opponent_catalogue["latest_opponent_id"]

            pool_ids = list(self.opponent_catalogue["opponent_pool_ids"])

            if pool_ids and rng.random() < self.historical_probability:
                opponent_id = rng.choice(pool_ids)

            else:
                opponent_id = latest_id

            self.opponent_refcounts[opponent_id] += 1

            return opponent_id

    def release_opponent_id(self, opponent_id):
        with self.opponent_lock:
            if opponent_id not in self.opponent_refcounts:
                raise RuntimeError(f"Unknown opponent ID: {opponent_id}")

            count = self.opponent_refcounts[opponent_id]

            if count <= 0:
                raise RuntimeError(f"Invalid reference count for {opponent_id}")

            self.opponent_refcounts[opponent_id] = count - 1

#To return a copy of the given network:
def make_opponent_snapshot(network):
    snapshot = copy.deepcopy(network)
    snapshot.eval()

    for param in snapshot.parameters():
        param.requires_grad_(False)

    return snapshot

#To return a network with the given state dictionary:
def network_from_state_dict(state_dict):

    from Network import ConvolutionalNeuralNetwork

    network = ConvolutionalNeuralNetwork().to(device)

    network.load_state_dict(state_dict)
    network.eval()

    for param in network.parameters():
        param.requires_grad_(False)

    return network

def worker_process(
    worker_id,
    request_queue,
    response_queue,
    transition_queue,
    opponent_info,
    opponent_refcounts,
    opponent_lock
):

    import torch

    inference_client = InferenceClient(worker_id, request_queue, response_queue)

    opponent_manager = OpponentManager(
        opponent_info,
        opponent_refcounts,
        opponent_lock
    )

    env = VectorizedEnv(
        num_envs=envs_per_process,
        opponent_manager=opponent_manager,
        inference_client=inference_client,
        worker_id=worker_id
    )

    states, masks = env.reset()

    while True:
        #To compute the agent's action in each environment:
        actions = env.mcts_actions(num_simulations=7)
        #To compute the transition in each environment:
        next_states, masks_next, rewards, dones, _ = env.step(actions)

        transitions = []

        for i in range(len(states)):
            transitions.append((
                states[i],
                actions[i],
                rewards[i],
                next_states[i],
                masks[i],
                masks_next[i],
                dones[i]
            ))

        transition_queue.put(transitions)

        states = next_states
        masks = masks_next

def process_inference_requests(
    request_queue,
    response_queues,
    opponent_networks,
    policy_net,
    device
):

    import torch
    import numpy as np
    from Policy import select_actions_batch

    requests = []

    while True:
        try:
            requests.append(request_queue.get_nowait())

        except queue.Empty:
            break

    if not requests:
        return

    action_groups = {}
    value_requests = []

    for request in requests:
        if request["type"] == "actions":
            opponent_id = request["opponent_id"]

            action_groups.setdefault(
                opponent_id, []
            ).append(request)

        elif request["type"] == "values":
            value_requests.append(request)

    for opponent_id, group in action_groups.items():
        try:
            network = opponent_networks[opponent_id]

            game_states = []

            for request in group:
                game_states.extend(request["game_states"])

            moves = select_actions_batch(
                game_states,
                network,
                device
            )

        except Exception as e:
            for request in group:
                response_queues[request["worker_id"]].put({
                    "request_id": request["request_id"],
                    "error": str(e)
                })

            continue

        offset = 0

        for request in group:
            count = len(request["game_states"])

            result = moves[offset:offset + count]

            response_queues[request["worker_id"]].put({
                "request_id": request["request_id"],
                "result": result
            })

            offset += count

    if value_requests:
        observations = []
        masks = []

        for request in value_requests:
            observations.extend(request["observations"])
            masks.extend(request["masks"])

        states_tensor = torch.as_tensor(
            np.asarray(observations, dtype=np.float32),
            device=device
        )

        masks_tensor = torch.as_tensor(
            np.asarray(masks, dtype=np.bool_),
            device=device
        )

        with torch.inference_mode():
            q_values, _ = policy_net(states_tensor)
            q_values = q_values.masked_fill(~masks_tensor, -torch.inf)

            values = q_values.max(dim=1).values.tolist()

        offset = 0

        for request in value_requests:
            count = len(request["observations"])

            result = values[offset:offset + count]

            response_queues[request["worker_id"]].put({
                "request_id": request["request_id"],
                "result": result
            })

            offset += count

def cleanup_opponent_networks(
    opponent_networks,
    opponent_catalogue,
    opponent_refcounts,
    opponent_lock
):

    import gc
    import torch

    with opponent_lock:
        keep_ids = {opponent_catalogue["latest_opponent_id"]}

        keep_ids.update(opponent_catalogue["opponent_pool_ids"])

        for opponent_id, count in list(opponent_refcounts.items()):
            if count > 0:
                keep_ids.add(opponent_id)

        obsolete_ids = [
            opponent_id
            for opponent_id in opponent_networks
            if opponent_id not in keep_ids
        ]

        for opponent_id in obsolete_ids:
            del opponent_networks[opponent_id]

            if opponent_id in opponent_refcounts:
                del opponent_refcounts[opponent_id]

    if obsolete_ids:
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == "__main__":

    mp.set_start_method("spawn", force=True)
    main()



    

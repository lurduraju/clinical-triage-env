from client import ClinicalTriageSequencerClient
from models import TriageAction

def print_observation(obs):
    print("\n" + "="*50)
    print(f"🕒 Time: {obs.current_time} | 🚨 Emergency: {obs.emergency_flag}")
    print(f"👨‍⚕️ Doctors: {obs.available_doctors} | 🛏️ ICU Beds: {obs.available_ICU_beds} | 🔬 Equipment: {obs.available_equipment}")
    print("-" * 50)
    print("🤒 PATIENT QUEUE:")
    if not obs.patient_list:
        print("   (Queue is empty!)")
    else:
        for p in obs.patient_list:
            icu_str = "⚠ NEEDS ICU" if p.needs_ICU else ""
            print(f"  [ID: {p.id}] {p.condition} | Severity: {p.severity_score:.2f} | Wait: {p.waiting_time} {icu_str}")
    print("="*50)

def main():
    base_url = "http://127.0.0.1:8000" # The standard port configured in README
    print(f"Connecting to environment at {base_url}...")
    
    client = ClinicalTriageSequencerClient(base_url=base_url)
    
    with client.sync() as env:
        # Start a new episode on easy mode
        print("\n🏥 STARTING NEW SHIFT (EASY MODE) 🏥")
        step_result = env.reset(task="easy")
        obs = step_result.observation
        done = step_result.done
        
        while not done:
            print_observation(obs)
            
            print("\n📋 AVAILABLE ACTIONS:")
            print("  1. treat <patient_id>                   (e.g., treat 0)")
            print("  2. assign_resource <patient_id> <type>  (e.g., assign_resource 0 icu_bed)")
            print("  3. wait                                 (e.g., wait)")
            print("  4. exit                                 (quit the simulation)")
            
            user_input = input("\nEnter your decision > ").strip().lower()
            
            if user_input == "exit" or user_input == "quit":
                print("Exiting simulation...")
                break
                
            parts = user_input.split()
            if not parts:
                continue
                
            action_verb = parts[0]
            
            try:
                # Parse the user's string into an OpenEnv Action Object
                if action_verb == "treat" and len(parts) >= 2:
                    action = TriageAction(action_type="treat", patient_id=int(parts[1]))
                elif action_verb == "assign_resource" and len(parts) >= 3:
                    action = TriageAction(action_type="assign_resource", patient_id=int(parts[1]), resource_type=parts[2])
                elif action_verb == "wait":
                    action = TriageAction(action_type="wait")
                else:
                    print("❌ Invalid command format. Try again.")
                    continue
                    
                # Send the action to the server!
                step_result = env.step(action)
                obs = step_result.observation
                done = step_result.done
                
                print(f"\n✅ Action accepted! Reward received: {step_result.reward:.2f}")
                
            except ValueError:
                print("❌ Invalid patient ID. Must be a number.")
            except Exception as e:
                print(f"❌ Error sending action: {e}")
                
        # Game Over
        state = env.state()
        score = getattr(state, "episode_grade", None)
        if score is None:
            print("\n" + "*"*50)
            print("🏁 SHIFT ABORTED! (No final grade because episode didn't finish)")
            print("*"*50)
        else:
            print("\n" + "*"*50)
            print(f"🏁 SHIFT FINISHED! Final Graded Score: {score:.4f}/1.0000")
            print("*"*50)

if __name__ == "__main__":
    main()

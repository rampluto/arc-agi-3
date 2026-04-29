from arc_agi import Arcade, OperationMode
print("hello")
arc = Arcade(operation_mode=OperationMode.NORMAL)

envs = arc.get_environments()
for e in envs:
    env =  arc.make(e.game_id[:4])
    print(e.game_id[:4])
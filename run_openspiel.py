#######################################################
# "Asynchronous Predictive Counterfactual Regret Minimization+ Algorithm in Solving Extensive-Form Games" 
#######################################################

import LiteEFG


# Please use the following PCFR+ implementation as the PCFR+ implementation in the original code of LiteEFG only supports gamma={0,1}
class PCFRPlusGraph(LiteEFG.Graph):
    def __init__(self, gamma=1):
        super().__init__()
        with LiteEFG.backward(is_static=True):
            
            ev = 1.0 * LiteEFG.const(1, 0.0)
            self.strategy = LiteEFG.const(self.action_set_size, 1.0 / self.action_set_size)
            self.regret_buffer = LiteEFG.const(self.action_set_size, 0.0)

            self.avg_seq_strategy = LiteEFG.const(self.action_set_size, 0.0)
            self.avg_strategy = self.strategy.copy()
            self.iteration = LiteEFG.const(1, 0)
            self.weight = LiteEFG.const(1, 1)

        # RM+
        with LiteEFG.backward():
            self.iteration.inplace(self.iteration+1)
            self.weight.inplace(self.iteration**gamma)
        
            gradient = LiteEFG.aggregate(ev, aggregator="sum") + self.utility
            ev.inplace(LiteEFG.dot(gradient, self.strategy))
            self.regret_buffer.inplace(LiteEFG.maximum(self.regret_buffer + 1.0*(gradient - ev), 0.0))
            self.strategy.inplace(LiteEFG.normalize(self.regret_buffer + gradient - ev, p_norm=1.0, ignore_negative=True))

            self.avg_seq_strategy.inplace(self.avg_seq_strategy + self.weight * self.strategy * self.reach_prob)
            self.avg_strategy.inplace(self.avg_seq_strategy.normalize(p_norm=1.0, ignore_negative=True))
        
        print("===============Graph is ready for PCFR+===============")
        print()
        print("======================================================\n")

    def update_graph(self, env : LiteEFG.Environment) -> None:
        env.update(self.strategy, upd_player=1)
        env.update(self.strategy, upd_player=2)

    def current_strategy(self, type_name="last-iterate") -> LiteEFG.GraphNode:
        # when you use "last-iterate", the output is the average strategy
        return self.avg_strategy


class APCFRPlusGraph(LiteEFG.Graph):
    def __init__(self, alpha=1, gamma=1, upper_alpha=10):
        self.initial_alpha = alpha
        self.upper_alpha = upper_alpha
        super().__init__()
        with LiteEFG.backward(is_static=True):
            
            ev = 1.0 * LiteEFG.const(1, 0.0)
            self.strategy = LiteEFG.const(self.action_set_size, 1.0 / self.action_set_size)
            self.regret_buffer = LiteEFG.const(self.action_set_size, 0.0)

            self.avg_seq_strategy = LiteEFG.const(self.action_set_size, 0.0)
            self.avg_strategy = self.strategy.copy()
            self.iteration = LiteEFG.const(1, 0)
            self.weight = LiteEFG.const(1, 1)

            self.alpha = LiteEFG.const(1, alpha)

            self.old_imm_regret = LiteEFG.const(self.action_set_size, 0.0)
            self.new_imm_regret = LiteEFG.const(self.action_set_size, 0.0)
            self.imm_regret_gap = LiteEFG.const(self.action_set_size, 0.0)

            regret_t_and_t_plus_1_norm2 = 1.0 * LiteEFG.const(1, 0.0)
            self.imm_regret_gap_norm2 = 1.0 * LiteEFG.const(1, 0.0)

            self.imm_regret_gap_norm2_sum = LiteEFG.const(1, 0)
            regret_t_and_t_plus_1_norm2_sum = LiteEFG.const(1, 0)
        
        with LiteEFG.backward(color=0):
            self.iteration.inplace(self.iteration+1)
            self.weight.inplace(self.iteration**gamma)
        
            gradient = LiteEFG.aggregate(ev, aggregator="sum") + self.utility
            ev.inplace(LiteEFG.dot(gradient, self.strategy))

            self.new_imm_regret.inplace(gradient - ev)
            self.imm_regret_gap.inplace(self.old_imm_regret - self.new_imm_regret)

            regret_t_and_t_plus_1 = LiteEFG.maximum(self.regret_buffer + (0+1)*self.new_imm_regret, 0.0) - self.regret_buffer
            
            regret_t_and_t_plus_1_norm2 = LiteEFG.euclidean(regret_t_and_t_plus_1) #+ LiteEFG.aggregate(regret_t_and_t_plus_1_norm2, aggregator="sum")
            self.imm_regret_gap_norm2.inplace(LiteEFG.euclidean(self.imm_regret_gap))

            self.imm_regret_gap_norm2_sum.inplace(self.imm_regret_gap_norm2_sum + self.imm_regret_gap_norm2)
            regret_t_and_t_plus_1_norm2_sum.inplace(regret_t_and_t_plus_1_norm2_sum + regret_t_and_t_plus_1_norm2)
            self.alpha.inplace(LiteEFG.minimum(((self.imm_regret_gap_norm2_sum/regret_t_and_t_plus_1_norm2_sum))**0.5, self.upper_alpha))

            self.regret_buffer.inplace(LiteEFG.maximum(self.regret_buffer + (0+1)*(self.new_imm_regret), 0.0))
            self.old_imm_regret.inplace(1.0*self.new_imm_regret)

            self.strategy.inplace(LiteEFG.normalize(self.regret_buffer + (self.new_imm_regret)/(self.alpha+1), p_norm=1.0, ignore_negative=True))
            self.avg_seq_strategy.inplace(self.avg_seq_strategy + self.weight * self.strategy * self.reach_prob)
            self.avg_strategy.inplace(self.avg_seq_strategy.normalize(p_norm=1.0, ignore_negative=True))
        
        
        print(f"===============Graph is ready for APCFR+===============")
        print()
        print("======================================================\n")

    def update_graph(self, env : LiteEFG.Environment) -> None:
        env.update(self.strategy, upd_player=1)
        env.update(self.strategy, upd_player=2)

    def current_strategy(self, type_name="last-iterate") -> LiteEFG.GraphNode:
        # when you use "last-iterate", the output is the average strategy
        return self.avg_strategy


class SAPCFRPlusGraph(LiteEFG.Graph):
    def __init__(self, alpha=2, gamma=1):
        self.initial_alpha = alpha
        super().__init__()
        with LiteEFG.backward(is_static=True):
            
            ev = 1.0 * LiteEFG.const(1, 0.0)
            self.strategy = LiteEFG.const(self.action_set_size, 1.0 / self.action_set_size)
            self.regret_buffer = LiteEFG.const(self.action_set_size, 0.0)

            self.avg_seq_strategy = LiteEFG.const(self.action_set_size, 0.0)
            self.avg_strategy = self.strategy.copy()
            self.iteration = LiteEFG.const(1, 0)
            self.weight = LiteEFG.const(1, 1)
            
            self.alpha = LiteEFG.const(1, alpha)
            self.new_imm_regret = LiteEFG.const(self.action_set_size, 0.0)
        
        with LiteEFG.backward(color=0):
            self.iteration.inplace(self.iteration+1)
            self.weight.inplace(self.iteration**gamma)
        
            gradient = LiteEFG.aggregate(ev, aggregator="sum") + self.utility
            ev.inplace(LiteEFG.dot(gradient, self.strategy))

            self.new_imm_regret.inplace(gradient - ev)
            self.regret_buffer.inplace(LiteEFG.maximum(self.regret_buffer + (0+1)*(self.new_imm_regret), 0.0))

            self.strategy.inplace(LiteEFG.normalize(self.regret_buffer + (self.new_imm_regret)/(self.alpha+1), p_norm=1.0, ignore_negative=True))
            self.avg_seq_strategy.inplace(self.avg_seq_strategy + self.weight * self.strategy * self.reach_prob)
            self.avg_strategy.inplace(self.avg_seq_strategy.normalize(p_norm=1.0, ignore_negative=True))
        
        
        print(f"===============Graph is ready for SAPCFR+===============")
        print()
        print("======================================================\n")

    def update_graph(self, env : LiteEFG.Environment) -> None:
        env.update(self.strategy, upd_player=1)
        env.update(self.strategy, upd_player=2)

    def current_strategy(self, type_name="last-iterate") -> LiteEFG.GraphNode:
        # when you use "last-iterate", the output is the average strategy rather than the lastest strategy
        return self.avg_strategy


def train(graph, traverse_type, iter, print_freq, convergence_type="last-iterate", game_env="leduc_poker", csv_filename = "exploitability_log.csv", out_to_file=True):
    import LiteEFG
    from tqdm import tqdm
    import pyspiel
    import csv
    game = pyspiel.load_game(game_env)
    env = LiteEFG.OpenSpielEnv(game, traverse_type=traverse_type, regenerate=False)
    env.set_graph(graph)

    with open(csv_filename, mode='w', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        # Write headers
        csv_writer.writerow(['Iteration', 'Exploitability', 'Best Exploitability'])

        pbar = tqdm(total=iter)
        best_exp = 1e9
        for i in range(iter):
            graph.update_graph(env)
            env.update_strategy(graph.current_strategy(), update_best=(convergence_type == "best-iterate"))
                
            if (i+1) % print_freq == 0 or i==0:
                exploitability = sum(env.exploitability(graph.current_strategy(), convergence_type))
                best_exp = min(best_exp, exploitability)
                pbar.set_description(f'iterations:{i+1}, Exploitability: {exploitability:.20f}, Best: {best_exp:.20f}') 
                pbar.update(print_freq)

                # Write current state to CSV
                if out_to_file:
                    csv_writer.writerow([i+1, exploitability, best_exp])
                    csv_file.flush()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    # the games that we used
    # game_envs = ["kuhn_poker",
    #         "leduc_poker", 
    #         "battleship(board_width=3,board_height=2,num_shots=3,ship_sizes=[2],ship_values=[2],allow_repeated_shots=False)", # following the settings in PDCFRPLus
    #         "liars_dice(dice_sides=4)",
    #         "liars_dice(dice_sides=5)",
    #         "liars_dice(dice_sides=6)",
    #         "turn_based_simultaneous_game(game=goofspiel(imp_info=True,num_cards=4,players=2,points_order=descending))",
    #         "turn_based_simultaneous_game(game=goofspiel(imp_info=True,num_cards=5,players=2,points_order=descending))",
    #         "turn_based_simultaneous_game(game=goofspiel(imp_info=True,num_cards=6,players=2,points_order=descending))",
    #         ]  

    parser.add_argument("--game", type=str, default="kuhn_poker")
    parser.add_argument("--traverse_type", type=str, choices=["Enumerate", "External"], default="Enumerate")
    parser.add_argument("--iter", type=int, default=2000)
    parser.add_argument("--print_freq", type=int, default=100)

    args = parser.parse_args()


    train(APCFRPlusGraph(gamma=2, upper_alpha=5), traverse_type=args.traverse_type, convergence_type="last-iterate", iter=args.iter, print_freq=args.print_freq, game_env=args.game, out_to_file=False)

    train(SAPCFRPlusGraph(gamma=2, alpha=2), traverse_type=args.traverse_type, convergence_type="last-iterate", iter=args.iter, print_freq=args.print_freq, game_env=args.game, out_to_file=False)

    train(PCFRPlusGraph(gamma=2), traverse_type=args.traverse_type, convergence_type="last-iterate", iter=args.iter, print_freq=args.print_freq, game_env=args.game, out_to_file=False)

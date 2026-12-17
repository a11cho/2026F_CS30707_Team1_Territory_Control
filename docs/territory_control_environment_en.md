# How the Environment Works in Territory Control

CS30707 Team 1 · Report v1

## 1. Match setup and available actions

Red and blue each field three agents. The report uses an **8×8 board, a maximum of 800 ticks, and a respawn delay of zero ticks**. At the start, red owns the 32 tiles on the left and blue owns the 32 tiles on the right. The seed selects three distinct rows, with one agent from each team facing the other across the boundary in each row.

This is an example starting board. Lowercase `r` and `b` are empty red and blue tiles. Uppercase `R` and `B` mark tiles occupied by agents on those teams.

~~~text
r r r r | b b b b
r r r R | B b b b
r r r r | b b b b
r r r R | B b b b
r r r r | b b b b
r r r r | b b b b
r r r R | B b b b
r r r r | b b b b
~~~

An agent’s final action is to **wait**, **move one tile up, down, left, or right**, or **attack one adjacent tile in any of those directions**. The action mask blocks targets outside the board and prevents an agent from attacking again on the tick after an attack. A dead agent can only wait. Agents may submit moves into occupied or enemy tiles. The environment resolves whether the move succeeds and whether the agent survives during the tick.

## 2. Action collection and visibility

| Protocol | How actions are collected within a tick |
| --- | --- |
| Independent (Vanilla) | Each agent submits one final action. Other teammates’ actions for the current tick are hidden during selection. |
| Sequential | Agents submit final actions once, in a fixed order. The second teammate sees the first teammate’s committed action, and the third sees both earlier commitments. |
| Feedback | All agents first submit proposals. At the end of that round, the team’s proposals are frozen and revealed. Agents see those proposals when submitting their final actions in the second round. |

Opponents’ submissions stay hidden. The board and tick number stay fixed during collection. Once both teams’ final actions have been collected, the environment advances by one tick.

## 3. Resolving one tick

| Order | Step | Result |
| --- | --- | --- |
| 1 | Validate actions | Missing actions and actions prohibited by the mask are treated as waits. |
| 2 | Count attacks and update ownership | Count valid attacks from the starting positions by target tile and team. The team with more attacks takes the tile. Equal attack counts preserve its current owner. |
| 3 | Resolve deaths after attacks | After ownership is updated, agents standing on enemy tiles die. Their submitted moves are canceled, and they vacate their tiles. |
| 4 | Resolve moves simultaneously | Resolve the surviving agents’ moves together. All moves targeting the same tile fail. An agent can enter a tile its occupant successfully vacates. Two-agent swaps fail, and longer movement cycles are allowed. |
| 5 | Resolve deaths after movement | After movement is applied, agents standing on enemy tiles die. |
| 6 | Check termination, process respawns, and assign rewards | Check whether the match is over. If it continues, process respawns. Then calculate rewards for the tick. |

### Attack resolution · Compare both teams’ attack counts per tile

1. **Collect attacks.** Count only final attack actions from agents that are alive and allowed to attack at the start of the tick. Each attack adds one to its team’s count on one tile adjacent to the agent’s starting position. Agents can target either friendly or enemy tiles.
2. **Determine each tile’s owner.** Add up the attacks on that tile by team. The team with more attacks becomes the owner. A tie preserves the original owner. The environment counts all attacks from the starting positions before updating ownership, so a valid attack still counts if its agent dies in the same attack phase.
3. **Record captures and deaths.** A capture is recorded when ownership changes. An agent whose current tile becomes enemy territory dies before movement. A valid attack prevents the agent from attacking on the next tick, regardless of the outcome.

| Attacks on a tile originally owned by blue | Result |
| --- | --- |
| Red 1, blue 1 | The counts tie and blue keeps the tile. |
| Red 2, blue 1 | Red captures the tile. Both red attackers are recorded as contributors. |
| Red 0, blue 1 | Blue keeps the tile. Ownership stays the same, so no capture is recorded. |

### Movement collisions · Check shared destinations and occupancy

1. **Collect moves from attack survivors.** Agents that died in the attack phase are removed from the move candidates. Their former tiles count as vacant.
2. **Reject moves that share a destination first.** If two or more agents try to enter the same tile, all of those moves fail. This applies to teammates and opponents alike.
3. **Follow the occupant of each destination.** A move into a vacant tile succeeds. If another agent occupies the destination, that agent must successfully move out in the same tick. For a chain of moves, the environment follows the chain to its last tile. A chain ending in a vacant tile succeeds. If an occupant waits or its move fails, moves following it in the chain also fail. Two-agent swaps fail. Longer cycles succeed if their destinations are uncontested.
4. **Apply the move results together.** Agents whose moves fail stay on their original tiles. An agent that successfully enters an enemy tile dies immediately after movement.

| Example move requests | Result |
| --- | --- |
| A and B move into the same vacant tile | Both moves fail. |
| A moves into B’s tile and B moves into a vacant tile | Both moves succeed. |
| A moves into B’s tile and B waits or loses a destination collision | A’s move also fails. |
| A and B move into each other’s tiles | Both moves fail as a swap. |
| Four agents each move one tile clockwise around a 2×2 square | All moves succeed because the destinations are distinct and all four tiles are vacated together. |

### Example · Attacking and entering the same tile

The diagram shows a 3×3 part of the board. The center is an empty blue tile. Red agent `R1` attacks downward and `R2` moves right. Blue agent `B1` is the only agent whose action changes between the two cases. `*` marks the tile where `R2` dies.

~~~text
   S             A             B
 r R1  b       r R1  b       r R1  b
R2  b  b       r R2  b       r b*  b
 r B1  b       r B1  b       r B1  b
~~~

| Diagram | B1’s action | Attack outcome | Result after movement |
| --- | --- | --- | --- |
| S | Actions are pending | Blue owns the center tile. | R2 is to the left of the center tile. |
| A | Wait | Red captures the center tile with one attack against zero. | R2 enters the now-friendly tile and survives. |
| B | Attack upward | Each team attacks once, so blue keeps the center tile. | R2 enters the tile, then dies from standing on enemy territory. |

A and B show the state after deaths from movement are resolved. Respawns are processed afterward.

## 4. Termination, respawns, and rewards

**Termination and outcome.** The match ends at tick 800 or when a team has **zero surviving agents and zero owned tiles**. The team with more tiles on the final board wins. Equal tile counts yield a draw.

**Respawns.** If the match continues, eligible agents respawn on randomly selected vacant friendly tiles. In the report setup, an agent can respawn at the end of the tick in which it died and act from the next tick onward. If no friendly tile is vacant, the agent waits. Respawns are skipped on the final tick.

**Team rewards.** After each tick, all members of a team receive the same reward, including agents waiting to respawn.

| Report condition | Calculation |
| --- | --- |
| Terminal reward only (`w = 0`) | Nonfinal ticks give zero. The final tick gives +1 for a win, 0 for a draw, and −1 for a loss. |
| Terminal reward plus territory gap (`w = 1/64`) | After each tick, pay `(friendly tiles − opponent tiles) ÷ 64`. On the final tick, also add the win, draw, or loss reward. |

If red owns 36 tiles and blue owns 28 on the final board, the terminal-only rewards on the last tick are **+1** for red and **−1** for blue. Adding the territory gap gives red **+1 + 8/64 = +1.125** and blue **−1 − 8/64 = −1.125**.

**What the tick result records.** The result records the tick number, team tile counts before and after the tick, each agent’s reward and its components, and whether and why the match ended. Events include attacks, captures, moves, deaths, and respawns. Death events distinguish casualties after attacks from those after movement.

# Data Structures Learning Path for Physics + Machine Learning

This repo now includes a first-principles learning track for rebuilding coding fluency around data structures, algorithms, and scientific computing intuition.

## Guiding principles

1. **Start from geometry, not syntax.** Every data structure is introduced as a shape for organizing relationships: a line, branching hierarchy, neighborhood map, frontier, or memory table.
2. **Ask what question the structure answers quickly.** We choose arrays, stacks, queues, trees, heaps, or graphs by asking which operation must become easy.
3. **Code after drawing the invariant.** Before implementing, identify the invariant that must remain true after every operation.
4. **Use notebooks as active laboratories.** Each algorithm notebook should contain short explanations, runnable code, prediction prompts, TODO cells, and reflection questions.
5. **Connect to computational science.** Examples should connect to grids, meshes, dependency graphs, state spaces, physics simulations, and ML computation graphs.

## Sequence

| Stage | Data structures | Core intuition | Algorithms to implement |
| --- | --- | --- | --- |
| 0 | Python lists, tuples, dictionaries, sets | Containers trade off order, lookup, mutation, and uniqueness. | Frequency maps, adjacency lists, grid neighbors |
| 1 | Stack and queue | A frontier is a memory of “what to explore next”; policy changes behavior. | Parentheses checking, BFS, iterative DFS |
| 2 | Recursion and call stacks | Recursion is an implicit stack of unfinished subproblems. | Recursive DFS, tree traversal, flood fill |
| 3 | Trees | A tree is a hierarchy with exactly one path from root to each node. | Preorder/inorder/postorder, binary search tree search |
| 4 | Graphs | A graph is a local-neighborhood model of relationships. | BFS shortest path, DFS components, topological sort |
| 5 | Priority queues / heaps | Explore the most promising frontier item first. | Dijkstra, A*, event simulation |
| 6 | Union-find | Track connected components without repeatedly traversing the graph. | Percolation, Kruskal MST |
| 7 | Dynamic programming tables | Cache overlapping subproblems as a geometry of states. | Grid paths, edit distance, knapsack |

## Notebook template expectations

Every algorithm notebook should include:

- **First-principles motivation:** what pain appears if we only use primitive containers?
- **Visual model:** ASCII diagrams, matplotlib sketches, or Manim animation plan.
- **Invariant:** the statement that remains true while the algorithm runs.
- **Manual trace:** a tiny example where the learner predicts the next state.
- **Reference implementation:** readable Python with type hints.
- **TODO implementation:** scaffolded exercises with assertions.
- **Probe questions:** why this structure, what breaks if we change it, and how it maps to scientific computing.

## Animation review workflow

For mathematical animations, create Manim scenes in a separate file and render draft videos. Before presenting a video, spawn a dedicated review sub-agent whose role is to inspect the rendered animation for conceptual clarity, pacing, visual contrast, label accuracy, and whether the context is explained before the mechanics. If the reviewer reports issues, revise and repeat until the animation is clear enough to teach from.

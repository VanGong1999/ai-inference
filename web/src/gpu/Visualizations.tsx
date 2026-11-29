import { Architecture, Kernel, Memory } from "./HardwareScenes";
import {
  Accesses,
  Divergence,
  Occupancy,
  Roofline,
  Scheduling,
} from "./PerformanceScenes";
import { Compilation, Graphs, Host, Tensor } from "./SoftwareScenes";
import type { SceneProps } from "./scene";
export function Visualizations(props: SceneProps) {
  switch (props.id) {
    case "architecture":
      return <Architecture {...props} />;
    case "kernel":
      return <Kernel {...props} />;
    case "divergence":
      return <Divergence {...props} />;
    case "memory":
      return <Memory {...props} />;
    case "coalescing":
    case "banks":
      return <Accesses {...props} />;
    case "scheduling":
      return <Scheduling {...props} />;
    case "occupancy":
      return <Occupancy {...props} />;
    case "roofline":
      return <Roofline {...props} />;
    case "tensor":
      return <Tensor {...props} />;
    case "compilation":
      return <Compilation {...props} />;
    case "graphs":
      return <Graphs {...props} />;
    default:
      return <Host {...props} />;
  }
}

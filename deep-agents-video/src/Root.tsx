import {Composition} from "remotion";
import {MyComponent} from "./Composition";

export const RemotionRoot: React.FC = () => (
  <Composition id="DeepAgentsIntro" component={MyComponent} durationInFrames={600} fps={30} width={1280} height={720} defaultProps={{}} />
);

import { QuartzComponent, QuartzComponentConstructor } from "./types"
// @ts-ignore
import script from "./scripts/story.inline"
import style from "./styles/story.scss"

// Renders nothing: it only ships the script and styles behind `.story-rail` and `figure.viz`,
// which are written directly in the project pages. Both do nothing on every other page.
export default (() => {
  const StoryVisuals: QuartzComponent = () => null
  StoryVisuals.css = style
  StoryVisuals.afterDOMLoaded = script
  return StoryVisuals
}) satisfies QuartzComponentConstructor

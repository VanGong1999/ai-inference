import { useOutletContext } from "react-router-dom";
export type Shelf = { saved: string[]; toggleSave: (id: string) => void };
export const useShelf = () => useOutletContext<Shelf>();
